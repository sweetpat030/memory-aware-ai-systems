"""Optional validation with the original, trusted local Python KV implementation."""
import argparse
import importlib.util
import sys
import numpy as np
from reference.attention import partitioned
from workloads.synthetic import sample


def main(path):
    spec = importlib.util.spec_from_file_location("original_kv",path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    for length in [1,17,129,1024]:
        q,k,v = sample(length,64,42)
        gold = mod._causal_attention(q[None,:],k,v)[0][0]
        out = partitioned(q,k,v,np.arange(length)//16%8,8)
        np.testing.assert_allclose(out,gold,atol=2e-5,rtol=2e-5)
        print(f"Existing KV newest row L={length} max_abs={np.max(abs(out-gold)):.8g} PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trusted_module")
    main(parser.parse_args().trusted_module)
