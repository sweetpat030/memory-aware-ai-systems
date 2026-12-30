"""Analytical model conditioned on discrete block replay. GB/s = bytes/ns."""
import json
from pathlib import Path
from math import ceil
from collections import Counter
from memory.blocks import replay
from mapping.planner import plan

BASE = json.loads((Path(__file__).resolve().parents[1]/"experiments/configs/lab8.json").read_text())


def pipeline(stages, waves, overlap):
    # Equal-wave fluid approximation. Expose bottleneck and non-overlapped tails.
    dominant = max(stages,key=stages.get)
    parts = {k:v if k==dominant or not overlap else v/waves for k,v in stages.items()}
    return dominant,parts


def estimate(c, requested, mask_counts=None):
    path, fallback, reserve, scratch = plan(c,requested)
    trace,load = replay(c,mask_counts)
    active = [p for p in trace if p.live]
    N,peak = sum(load), max(load)
    B,n,d,t,w = (c[k] for k in ("batch","banks","d","block","storage"))
    row = d*w
    seqs = len({p.seq for p in active})
    pairs = len({(p.seq,p.bank) for p in active})
    local = path!="central"
    full = path=="pim"
    # Pin complete logical blocks from the head of the trace in warm runs.
    # Central retains both K and V, hybrid only V. PIM scans in place.
    slots = (c["sram"]-reserve)//(row*t*(1 if local else 2))
    pinned = active[:slots] if c["warm"] and not full else []
    hit = Counter()
    for p in pinned:
        hit[p.bank]+=p.live
    hits=sum(hit.values())
    k_miss=N if local else N-hits
    v_miss=N-hits
    internal=[(2*x-hit[i]*(1 if local else 2))*row for i,x in enumerate(load)]
    migrated=0
    if c["migrate"] and c["layout"]!="stripe":
        old,_=replay(dict(c,layout="stripe"),mask_counts)
        # Count full blocks. Same-bank address compaction also incurs moves.
        migrated=sum((a.bank,a.address)!=(b.bank,b.address) for a,b in zip(trace,old))*2*row*t
    qlogical = pairs*row if local else 0
    qwire = seqs*row if local and c["multicast"] else qlogical
    stats = pairs*8 if full else 0
    vectors = pairs*d*4 if full else 0
    logits = 4*N if path=="hybrid" else 0
    kv_ext = (0 if local else k_miss*row)+(0 if full else v_miss*row)
    # Cached descriptors, one 16-byte request per endpoint and query.
    metadata = 16*(pairs if local else seqs)
    outgoing = kv_ext+stats+vectors+logits
    link_bytes = qwire+metadata+outgoing+2*migrated
    # Output is consumed by central logic and is written to SRAM.
    out = B*d*4
    cache_bytes = (2*N-k_miss-v_miss)*row
    # Total throughput cap if bank engines come from a fixed MAC pool.
    added = n*c["local_mac"] + c["merge_mac"] if local else 0
    cmac = c["central_mac"]-(added if c["equal_mac"] else 0)
    if cmac <= 0 and not full:
        raise ValueError("no central MACs left")
    # Block-wise online rescaling per non-first tile. Combine via axpy,
    # represented by two scale-MAC equivalents per vector component.
    counts=Counter(p.bank for p in active)
    bank_queries=Counter(b for _,b in {(p.seq,p.bank) for p in active})
    bank_time=[]
    for i,x in enumerate(load):
        rescales=counts[i]-bank_queries[i] if full else 0
        macs=x*d*(2 if full else 1)+rescales*2*(d+1)
        exp=(x+2*rescales) if full else 0
        bank_time.append(macs/c["local_mac"]+exp/c["local_exp"])
    rescales=max(0,len(active)-seqs)
    ctime=0 if full else ((N*d*(1 if local else 2)+2*rescales*(d+1))/cmac
                         +(N+2*rescales)/c["central_exp"])
    stages=dict(bank_read=max(internal)/c["bank_bw"],
                local_compute=max(bank_time) if local else 0,
                external=(kv_ext+logits)/c["link"],
                sram_read=cache_bytes/c["sram_bw"],central_compute=ctime)
    waves=max(1,max(counts.values(),default=0))
    bottleneck, exposed = pipeline(stages,waves,c["overlap"])
    transfers=stats+vectors
    # Conservative post-barrier non-overlap of shared link, reducer port and math.
    exposed["return"] = transfers/c["link"]+transfers/c["reduce_bw"]
    merges=pairs-seqs
    exposed["merge"] = (merges*(c["merge_ns"]+2*(d+1)/c["merge_mac"]+
                           2/c["central_exp"]) if full and not c["free_merge"] else 0)
    exposed["control"] = c["launch_ns"]+(c["dispatch_ns"] if local and pairs else 0)
    exposed["request"] = (metadata+qwire)/c["link"]
    exposed["migration"] = 2*migrated*(1/c["link"]+1/c["bank_bw"])
    exposed["finalize"] = out/c["sram_bw"]+seqs*d/c["merge_mac"]
    total = sum(exposed.values())
    return dict(requested=requested,path=path,fallback=fallback,rows=N,
        peak=peak,util=N/(n*peak) if peak else 0,pairs=pairs,waves=waves,
        per_bank="|".join(map(str,load)),allocation=len(trace)*2*t*row,
        reserve=reserve,local_buffer=scratch,cache_hits=hits,extra_mac=0 if c["equal_mac"] else added,
        central_rate=cmac,internal=sum(internal),external_k=0 if local else row*k_miss,
        external_v=0 if full else row*v_miss,logical_q=qlogical,physical_q=qwire,
        logits=logits,weights=0,stats=stats,partial_v=vectors,metadata=metadata,
        packing=0,migration_link=2*migrated,migration_internal=2*migrated,
        local_fill=sum(internal) if local else 0,central_fill=outgoing,
        sram_read=cache_bytes,final_sram=out,link_bytes=link_bytes,
        fallback_bytes=link_bytes if fallback!="none" else 0,
        useful_mac=N*2*d,link_mac_per_byte=N*2*d/link_bytes if link_bytes else 0,
        stream_limit=bottleneck,critical=max(exposed,key=exposed.get),
        **{"raw_"+k+"_ns":v for k,v in stages.items()},
        **{"time_"+k+"_ns":v for k,v in exposed.items()},ns=total)
