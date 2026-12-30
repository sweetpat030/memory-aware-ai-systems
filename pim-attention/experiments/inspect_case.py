"""Inspect a single paired configuration without changing saved results."""
import argparse
import json
from pathlib import Path
from models.cost import BASE, estimate
from experiments.run import ARCH


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path)
    for name,value in BASE.items():
        if type(value)==bool:
            p.add_argument("--"+name,action=argparse.BooleanOptionalAction,default=None)
        else:
            typ=type(value) if name in ("banks","d","L","storage","block","batch","capacity",
                                        "scratch","sram","layout") else float
            p.add_argument("--"+name,type=typ)
    args=vars(p.parse_args())
    path=args.pop("config")
    extra=json.loads(path.read_text(encoding="utf-8")) if path else {}
    if extra.keys()-BASE.keys():
        p.error("unknown configuration field")
    c={**BASE,**extra,**{k:v for k,v in args.items() if v is not None}}
    rows=[estimate(c,a) for a in ARCH]
    print("Analytical estimates | time for one decode step in this batch")
    for r in rows:
        print(f"{r['requested']:>8} via {r['path']:>7}  {r['ns']/1000:9.4f} us  "
              f"link={r['link_bytes']:>10,} B  critical={r['critical']}  fallback={r['fallback']}")
    print("Minimum modeled time:",min(rows,key=lambda r:r['ns'])['path'])


if __name__=="__main__":
    main()
