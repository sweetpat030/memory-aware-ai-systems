import numpy as np
import pytest
from memory.blocks import replay
from models.cost import BASE,estimate
from experiments.run import ARCH,skew
from reference.attention import dense,partitioned
from workloads.synthetic import sample


def test_hand_bytes():
    a,h,p=[estimate(BASE,x) for x in ARCH]
    assert a["external_k"]+a["external_v"]==2**21
    assert h["external_k"]==0 and h["external_v"]==2**20
    assert h["logits"]==16384 and h["weights"]==0
    assert p["logical_q"]==2048 and p["physical_q"]==256
    assert p["stats"]+p["partial_v"]==4160
    assert p["link_bytes"]==4544 and p["internal"]==2**21
    assert p["pairs"]==8 and p["peak"]==512


@pytest.mark.parametrize("arch",ARCH)
@pytest.mark.parametrize("layout",["contiguous","stripe","aware"])
@pytest.mark.parametrize("warm",[True,False])
def test_conservation(arch,layout,warm):
    c=dict(BASE,batch=3,L=511,banks=7,warm=warm,layout=layout,migrate=True)
    r=estimate(c,arch)
    assert r["internal"]+r["sram_read"]==2*511*3*128*2
    assert r["link_bytes"]==sum(r[k] for k in ["external_k","external_v","physical_q",
             "metadata","stats","partial_v","logits","migration_link","weights","packing"])
    assert sum(x for k,x in r.items() if k.startswith("time_"))==pytest.approx(r["ns"])
    assert r["ns"]<=estimate(dict(c,overlap=False),arch)["ns"] or warm
    trace,loads=replay(c)
    assert sum(loads)==511*3 and len({(p.bank,p.address) for p in trace})==len(trace)
    assert all(p.address+8192<=c["capacity"] for p in trace)


@pytest.mark.parametrize("layout",["contiguous","stripe","aware"])
def test_end_to_end_mapping(layout):
    c=dict(BASE,layout=layout)
    trace,loads=replay(c,skew(c))
    ids=np.repeat([p.bank for p in trace],16)
    mask=np.concatenate([np.arange(16)<p.live for p in trace])
    assert list(np.bincount(ids[mask],minlength=c["banks"]))==loads
    q,k,v=sample(4096,128,3)
    np.testing.assert_allclose(partitioned(q,k,v,ids,8,mask),dense(q,k,v,mask),rtol=2e-5,atol=2e-5)


def test_limit_and_transfer():
    a=estimate(BASE,"central")
    assert a["raw_external_ns"]==32768
    assert estimate(dict(BASE,banks=16),"central")["raw_external_ns"]==32768
    assert estimate(dict(BASE,multicast=False),"pim")["physical_q"]==2048
    assert estimate(dict(BASE,warm=True,sram=4194304),"central")["internal"]==0
    assert estimate(dict(BASE,equal_mac=True),"hybrid")["central_rate"]==352
    assert estimate(dict(BASE,local_mac=64,equal_mac=True),"pim")["fallback"]=="mac_budget"
    for kwargs in [dict(scratch=1),dict(colocated=False)]:
        r=estimate(dict(BASE,**kwargs),"pim")
        assert r["path"]=="central" and r["fallback_bytes"]==a["link_bytes"]


def test_zero_and_invalid():
    r=estimate(BASE,"pim",[0]*256)
    assert r["rows"]==r["pairs"]==r["link_bytes"]==0 and r["ns"]>0
    for arg in [dict(capacity=1),dict(sram=1)]:
        with pytest.raises(MemoryError):
            estimate(dict(BASE,**arg),"central")
    for arg in [dict(L=0),dict(link=0),dict(storage=3),dict(layout="unknown")]:
        with pytest.raises(ValueError):
            estimate(dict(BASE,**arg),"central")
    with pytest.raises(ValueError):
        replay(BASE,[99]*256)
