"""Check archived IR and optionally a newly built shared library without PyTorch."""
from dataclasses import make_dataclass, asdict
from pathlib import Path
from types import SimpleNamespace
import ctypes as ct
import json, re, sys
import numpy as np
from cost_model import graph_cost, PROFILES
from fusion_pass import fuse_linear_relu

root = Path(__file__).resolve().parents[1]
raw = (root / 'generated/generated.cpp').read_text()
params = {}
for key, layer, suffix in [('wv_0', '0', 'weight'), ('bv_0', '0', 'bias'),
                           ('wv_2', '2', 'weight'), ('bv_2', '2', 'bias')]:
    match = re.search(rf'{key}\[\d+\] = \{{([^}}]+)\}}', raw)
    params[layer + '.' + suffix] = np.array(
        [float(s.strip().rstrip('f')) for s in match.group(1).split(',')], dtype=np.float32)
lib = ct.CDLL(str(Path(sys.argv[1]).resolve())) if len(sys.argv) == 2 else None
records = json.loads((root / 'results/tests.json').read_text())
assert len(records) == 140 and all(t['status'] == 'PASS' for t in records)
print('Archive audit ONLY: 140 PASS records')
for batch in [1, 8]:
    def load(which):
        return json.loads((root / f'results/mini_ir_{which}_b{batch}.json').read_text())
    orig = SimpleNamespace(**load('baseline'))
    Node = make_dataclass('Node', list(orig.nodes[0]))
    orig.nodes = [Node(**r) for r in orig.nodes]
    fused = fuse_linear_relu(orig)
    assert [asdict(n) for n in fused.nodes] == load('fused')['nodes']
    for p in PROFILES:
        a, b = [graph_cost(g, params, p) for g in (orig, fused)]
        assert a['total_bytes'] - b['total_bytes'] == 2 * batch * 64 * 4
        assert a['matmul_flops'] == b['matmul_flops'] == 6144 * batch
        assert a['peak_resident_bytes'] == 12608 + batch * 512
        assert b['peak_resident_bytes'] == 12608 + batch * 384
        print(batch, p.name, a['total_bytes'], b['total_bytes'],
              a['peak_resident_bytes'], b['peak_resident_bytes'])
    orig.output_name = orig.nodes[0].name
    assert len(fuse_linear_relu(orig).nodes) == 3
    print('visible preactivation blocks fusion: PASS')
    if lib:
        rng = np.random.default_rng(20261101)
        err = 0.
        for x in [np.zeros((batch,32),'f'), np.ones((batch,32),'f'),
                  rng.standard_normal((batch,32)).astype('f')]:
            h = x @ params['0.weight'].reshape(64,32).T + params['0.bias']
            ref = np.maximum(h,0) @ params['2.weight'].reshape(16,64).T + params['2.bias']
            for name in ('baseline', 'fused'):
                fn = getattr(lib, f'{name}_b{batch}')
                fn.argtypes, fn.restype = [ct.c_void_p, ct.c_void_p], None
                y = np.empty_like(ref)
                fn(x.ctypes.data,y.ctypes.data)
                np.testing.assert_allclose(y,ref,rtol=1e-5,atol=1e-6)
                err = max(err,float(abs(y-ref).max()))
        print('six C++ vs NumPy checks PASS, max abs',err)
