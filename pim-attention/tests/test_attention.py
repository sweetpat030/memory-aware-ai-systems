import numpy as np
import pytest
from reference.attention import central, dense, partitioned, merge
from workloads.synthetic import example, sample

TOL = dict(atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("L,d,banks,tile", [(0,3,2,1),(1,1,8,3),(19,7,1,4),
                          (107,64,6,11),(512,128,8,16),(2049,96,5,31)])
def test_kernel(seed,L,d,banks,tile):
    q,k,v = sample(L,d,seed)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0,banks,L)
    keep = rng.random(L) > .35
    ref = dense(q,k,v,keep)
    for out in [central(q,k,v,keep,tile), partitioned(q,k,v,ids,banks,keep,tile),
                partitioned(q,k,v,banks-1-ids,banks,keep,1,"hybrid")]:
        assert out.dtype == np.float32 and np.isfinite(out).all()
        np.testing.assert_allclose(out,ref,**TOL)


def test_counterexample():
    q,k,v,ids = example()
    tr = []
    out = partitioned(q,k,v,ids,3,tile=1,trace=tr)
    np.testing.assert_allclose(out, [(1+2*4+4*10)/7], **TOL)
    np.testing.assert_allclose(out, dense(q,k,v), **TOL)
    assert tr[-1][2] is None
    a,b = tr[0][2],tr[1][2]
    assert not np.allclose((a[2]/a[1]+b[2]/b[1])/2,out)
    assert merge(None,None) is None
    np.testing.assert_allclose(merge(a,b)[2], [12.25], **TOL)


def test_extreme_and_mask():
    q,k,v,ids = example()
    k[:,0] = [10000, -10000, 10000]
    for keep in [np.zeros(3,bool), np.array([False,True,False]), None]:
        np.testing.assert_allclose(partitioned(q,k,v,ids,2,keep),dense(q,k,v,keep),**TOL)


@pytest.mark.parametrize("ids", [[-1,0,1],[0,2,0],[0,0],[0.,1.,1.]])
def test_invalid(ids):
    with pytest.raises(ValueError):
        partitioned(*example()[:3],ids,2)


def test_bad_inputs():
    q,k,v,ids = example()
    for args in [(q,k,v,ids,0),(q,k,v[:1],ids,2),(q,k,v,ids,2,[1,1,1]),
                 ([float("inf")],k,v,ids,2),(q,k,v,ids,2,None,0)]:
        with pytest.raises(ValueError):
            partitioned(*args)
