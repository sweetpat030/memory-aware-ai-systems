"""Replay one step of compact live-row prefixes in logical blocks."""
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Block:
    seq: int
    index: int
    live: int
    bank: int
    address: int
    tier: str = "banked"


def replay(c, mask_counts=None):
    B, n, L, t = c["batch"], c["banks"], c["L"], c["block"]
    pages = ceil(L/t)
    size = 2*t*c["storage"]*c["d"]
    slots = c["capacity"] // size
    if B*pages > slots*n:
        raise MemoryError("out of capacity even centrally: spill tier not modeled")
    live = [min(t,L-i*t) for i in range(pages)]*B
    if mask_counts is not None:
        if len(mask_counts)!=len(live) or any(not isinstance(x,int) or x<0 or x>y
                                                for x,y in zip(mask_counts,live)):
            raise ValueError("need a valid live count per block")
        live = list(mask_counts)
    load, used = [0]*n, [0]*n
    assigned = [None]*len(live)
    order = range(len(live))
    if c["layout"]=="aware":
        order = sorted(order,key=lambda i: -live[i])
    for i in order:
        if c["layout"]=="stripe":
            bank=i%n
        elif c["layout"]=="contiguous":
            bank=i*n//len(live)
        elif c["layout"]=="aware":
            bank=min((b for b in range(n) if used[b]<slots),
                     key=lambda b:(load[b],used[b],b))
        else:
            raise ValueError("unknown layout")
        assigned[i]=Block(i//pages,i%pages,live[i],bank,used[bank]*size)
        load[bank]+=live[i]
        used[bank]+=1
    return assigned,load
