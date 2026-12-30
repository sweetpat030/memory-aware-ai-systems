"""Run from the project root with python -m experiments.run."""
from dataclasses import asdict
import csv
from pathlib import Path
import numpy as np
from models.cost import BASE, estimate
from memory.blocks import replay
from reference.attention import dense, partitioned, central
from workloads.synthetic import sample, example

OUT=Path("results")
LENGTHS=[128,512,2048,4096,16384,32768]
RATES=[2,4,8,12,16,24,32,64]
ARCH=["central","hybrid","pim"]


def write(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def errors():
    records=[]
    for L in LENGTHS+[1,33,777,3073,12289]:
        for seed in [7,42,99]:
            d=96 if L in (777,3073,12289) else (64 if seed==7 else 128)
            q,k,v=sample(L,d,seed)
            rng=np.random.default_rng(seed)
            banks={7:1,42:8,99:13}[seed]
            ids=rng.integers(0,banks,L)
            keep=rng.random(L)>.14 if seed==99 else np.ones(L,bool)
            ref=dense(q,k,v,keep)
            for arch in ARCH:
                val=(central(q,k,v,keep) if arch=="central" else
                     partitioned(q,k,v,ids,banks,keep,mode=arch))
                err=np.abs(ref-val)
                norm=np.max(err/(2e-5+2e-5*abs(ref)))
                assert norm<=1 and np.isfinite(val).all()
                records.append(dict(L=L,d=d,seed=seed,banks=banks,path=arch,
                                    max_abs=err.max(),tolerance_fraction=norm))
    write("correctness.csv",records)
    print("E1",len(records),"checks, worst absolute",max(r["max_abs"] for r in records),
          "max tolerance fraction",max(r["tolerance_fraction"] for r in records))


def skew(c):
    # First portion hot, periodic hot blocks thereafter. Consume only the
    # first live rows per logical block, as in a pre-indexed sparse trace.
    return [16 if i<32 or i%8==0 else 1 for i in range(c["L"]//16)]


def experiment():
    rows=[]
    def trial(group,case,mask=None,**patch):
        c=dict(BASE,**patch)
        cost=[estimate(c,a,mask) for a in ARCH]
        winner=min(cost,key=lambda r:r["ns"])["path"]
        for item in cost:
            rows.append(dict(group=group,case=case,**c,**item,
                         speed=cost[0]["ns"]/item["ns"],winner=winner))
    for axis,vals in dict(L=LENGTHS,d=[64,128],batch=[1,4,8,16],
            banks=[1,2,4,8,16],link=[16,32,64,128,256,512],
            bank_bw=[4,8,16,32,64],local_mac=RATES,
            local_exp=[.01,.05,.125,.5,2,8],scratch=[4096,17000,32768,65536],
            merge_ns=[0,48,256,1024,4096,8192],
            storage=[1,2,4]).items():
        for x in vals:
            trial(axis,str(x),**{axis:x})
    for size in [32768,262144,1048576,2097152,4194304]:
        trial("warm",str(size),warm=True,sram=size)
    mask=skew(BASE)
    for layout in ["contiguous","stripe","aware"]:
        c=dict(BASE,layout=layout)
        trial("mapping",layout,mask,layout=layout)
        trace,_=replay(c,mask)
        write("trace_"+layout+".csv",[asdict(b) for b in trace])
    trial("mapping","move_once",mask,layout="aware",migrate=True)
    for rate in RATES:
        for length in LENGTHS:
            trial("grid",f"{rate}_{length}",local_mac=rate,L=length)
    for bw in [16,32,64,128,256,512]:
        for m in [0,48,256,1024,4096,8192]:
            trial("link_merge",f"{bw}_{m}",link=bw,merge_ns=m)
    for name,opts in {
        "base":{},"serial":{"overlap":False},"free_merge":{"free_merge":True},
        "free_dispatch":{"dispatch_ns":0},"unicast":{"multicast":False},
        "equal":{"equal_mac":True},"split":{"colocated":False},
        "slow_softmax":{"local_exp":.05},"small":{"L":128},
        "slow_dot":{"local_mac":4},"all_warm":{"warm":True,"sram":4194304}
    }.items():
        trial("ablation",name,**opts)
    for s,L,n,B,bw in [("h1",777,3,2,96),("h2",3073,6,3,40),("h3",12289,11,5,192)]:
        trial("holdout",s,L=L,d=96,banks=n,batch=B,link=bw)
    write("sweep.csv",rows)
    print(len(rows),"architecture rows,",len(rows)//3,"paired configurations")
    for r in rows:
        if r["requested"]=="pim" and r["group"] in ("ablation","holdout","mapping","L"):
            print(r["group"],r["case"],"winner",r["winner"],"PIM",round(r["ns"],2),
                  "ns, central/PIM",round(r["speed"],4),"fallback",r["fallback"])


def hand():
    q,k,v,ids=example()
    tr=[]
    result=partitioned(q,k,v,ids,2,trace=tr)
    assert np.allclose(result,7)
    for bank,rows,state in tr:
        print("bank",bank,rows,"(m,l,u)",state)
    print("dense",dense(q,k,v),"partitioned",result)
    c=dict(BASE,L=3,d=1,block=2,banks=2)
    for a in ARCH:
        r=estimate(c,a)
        print(a, {k:r[k] for k in ("internal","link_bytes","ns","logical_q","physical_q",
                                   "metadata","stats","partial_v","logits")})


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    hand()
    errors()
    experiment()
