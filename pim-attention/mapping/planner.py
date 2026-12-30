"""Legal execution choices. Always preserve the requested path in the record."""
ROUTES = {
    "central": ("central","central","central","none"),
    "hybrid": ("bank","central","central","scores+V"),
    "pim": ("bank","bank","bank","m,l,u"),
}


def plan(c, requested):
    if requested not in ROUTES:
        raise ValueError("unsupported kernel")
    checks = ["L","d","banks","batch","block","capacity","storage","scratch","sram"]
    if any(type(c[k]) != int or c[k]<=0 for k in checks):
        raise ValueError("invalid shape or capacity")
    if c["storage"] not in (1,2,4) or any(c[k]<=0 for k in (
        "link","bank_bw","reduce_bw","sram_bw","central_mac","local_mac",
        "central_exp","local_exp","merge_mac")) or min(c[k] for k in (
        "dispatch_ns","launch_ns","merge_ns"))<0:
        raise ValueError("invalid rate, size, or overhead")
    d,t,w = c["d"],c["block"],c["storage"]
    copies = 2 if c["overlap"] else 1
    # Q, running state, FP32 tile scores, K+V staging.
    central_buf = d*w + (d+2)*4 + copies*t*(2*d*w+4)
    need = {"central":0,"pim":central_buf,"hybrid":d*w+copies*t*(2*d*w+4)}
    if c["sram"]<central_buf:
        raise MemoryError("central streaming reserve unavailable")
    if requested!="central":
        if not c["colocated"]:
            return "central","split_KV",central_buf,0
        if c["scratch"]<need[requested]:
            return "central","scratch",central_buf,0
        if c["equal_mac"] and c["banks"]*c["local_mac"]+c["merge_mac"]>c["central_mac"]:
            return "central","mac_budget",central_buf,0
    return requested,"none",central_buf,need[requested]
