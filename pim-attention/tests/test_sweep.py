from collections import Counter
import pytest
from models.cost import estimate,BASE
from experiments.run import skew
from memory.blocks import replay


def test_manual_small():
    c=dict(BASE,L=3,d=1,block=2,banks=2)
    assert estimate(c,"pim")["ns"]==pytest.approx(311.3828125)
    assert estimate(c,"central")["link_bytes"]==28
    assert estimate(c,"pim")["link_bytes"]==58


def test_price_of_migration():
    before=estimate(BASE,"pim",skew(BASE))
    after=estimate(dict(BASE,layout="aware"),"pim",skew(BASE))
    switch=estimate(dict(BASE,layout="aware",migrate=True),"pim",skew(BASE))
    assert switch["ns"]>before["ns"]>after["ns"]
    assert switch["migration_link"]==2*223*8192
    assert before["rows"]==after["rows"]==1156
    assert 27 < (switch["ns"]-after["ns"])/(before["ns"]-after["ns"]) < 28


def test_tight_capacity():
    c=dict(BASE,L=33,banks=3,batch=2,capacity=16384,layout="aware")
    trace,_=replay(c,[0,1,1,0,1,1])
    assert Counter(p.bank for p in trace)=={0:2,1:2,2:2}


@pytest.mark.parametrize("arch",["pim","hybrid","central"])
def test_overlap_no_free_bandwidth(arch):
    r=estimate(BASE,arch)
    assert r["ns"]>=r["link_bytes"]/BASE["link"]
    serial=estimate(dict(BASE,overlap=False),arch)
    assert serial["ns"]>=r["ns"]>=max(v for k,v in r.items() if k.startswith("raw_"))
    for k in r:
        if k.startswith("raw_"):
            assert serial[k]==serial[k.replace("raw_","time_")]
