"""Single query, exact attention. FP64 dense oracle, FP32 streaming candidates."""
import math
import numpy as np


def inputs(q, k, v, mask, dtype):
    q, k, v = (np.asarray(x, dtype=dtype) for x in (q, k, v))
    if q.ndim != 1 or not q.size or k.ndim != 2 or k.shape[1:] != q.shape or v.shape != k.shape:
        raise ValueError("expected [d], [L,d], [L,d]")
    keep = np.ones(len(k), bool) if mask is None else np.asarray(mask)
    if keep.dtype != bool or keep.shape != (len(k),):
        raise ValueError("mask must be bool[L], true means keep")
    if not all(np.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("non-finite input")
    return q, k, v, keep


def dense(q, k, v, mask=None):
    q, k, v, keep = inputs(q, k, v, mask, np.float64)
    if not keep.any():
        return np.zeros_like(q)
    logits = (k[keep] @ q) / math.sqrt(q.size)
    e = np.exp(logits - logits.max())
    return (e / e.sum()) @ v[keep]


def merge(a, b):
    """An empty partition is None. Never compute exp(-inf - -inf)."""
    if a is None:
        return b
    if b is None:
        return a
    m = max(a[0], b[0])
    x, y = np.exp(a[0] - m), np.exp(b[0] - m)
    return m, x*a[1] + y*b[1], x*a[2] + y*b[2]


def grouping(ids, n):
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("bank count")
    ids = np.asarray(ids)
    if ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= n):
        raise ValueError("each row needs one legal bank")
    return ids


def partitioned(q, k, v, ids, banks, mask=None, tile=16, mode="pim", trace=None):
    q, k, v, keep = inputs(q, k, v, mask, np.float32)
    ids = grouping(ids, banks)
    if ids.shape != keep.shape or tile < 1 or mode not in ("pim", "hybrid"):
        raise ValueError("invalid partition, mode or tile size")
    total = None
    # Hybrid transmits row-indexed scores and V. Stream immediately into a
    # single central state. PIM keeps a distinct state per bank.
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        for bank in range(banks):
            rows = np.flatnonzero(keep & (ids == bank))
            local = None
            for j in range(0, len(rows), tile):
                t = rows[j:j+tile]
                s = (k[t] @ q) / np.float32(math.sqrt(q.size))
                m = s.max()
                e = np.exp(s - m)
                stats = (m, e.sum(), e @ v[t])
                if mode == "pim":
                    local = merge(local, stats)
                else:
                    total = merge(total, stats)
            if trace is not None:
                trace.append((bank, rows, local))
            total = merge(total, local)
        return np.zeros_like(q) if total is None else total[2] / total[1]


def central(q, k, v, mask=None, tile=16):
    return partitioned(q, k, v, np.zeros(len(k), int), 1, mask, tile)
