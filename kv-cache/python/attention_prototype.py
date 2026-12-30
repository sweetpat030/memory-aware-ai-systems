"""Single-head causal self-attention and append-only KV cache prototype.

Provenance:
    Reused verbatim from the user's verified CPU Attention & KV Cache prototype at
    `cxl-aware-kv-cache/kv_cache/attention.py` (original repository
    left untouched). Used here as the ground-truth single-layer / single-head
    reference showing exact `used_bytes` vs pre-allocated contiguous `allocated_bytes`.
"""

from dataclasses import dataclass
import math

import numpy as np


def _causal_attention(q, k, v):
    """Return the output and attention weights for the newest rows of K/V."""
    scores = (q @ k.T) / math.sqrt(q.shape[1])

    # Each query is paired with its absolute position in the full K/V prefix.
    key_count = k.shape[0]
    query_start = key_count - q.shape[0]
    query_positions = np.arange(query_start, key_count)[:, None]
    key_positions = np.arange(key_count)[None, :]
    logits = np.where(key_positions <= query_positions, scores, -np.inf)

    # Subtract a row maximum before exp to keep the softmax numerically stable.
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v, weights


@dataclass(frozen=True)
class SelfAttention:
    """Project each input row with three fixed (model_dim, head_dim) matrices."""

    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray

    def __post_init__(self):
        if self.w_q.ndim != 2 or 0 in self.w_q.shape or self.w_q.dtype.kind != "f":
            raise ValueError("Projection weights need a nonempty, two-dimensional float shape")
        for weight in (self.w_k, self.w_v):
            if weight.shape != self.w_q.shape or weight.dtype != self.w_q.dtype:
                raise ValueError("Q, K and V weight shapes and dtypes must match")

    def project_qkv(self, x):
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.w_q.shape[0]:
            raise ValueError("Input needs shape (tokens, model_dim) with at least one token")
        if x.dtype != self.w_q.dtype:
            raise ValueError("Input and projection dtypes must match")
        return x @ self.w_q, x @ self.w_k, x @ self.w_v

    def forward(self, x):
        """Recompute attention over all input positions."""
        return _causal_attention(*self.project_qkv(x))


class KVCache:
    """Append-only K/V buffers for a single sequence under fixed weights."""

    def __init__(self, attention: SelfAttention, capacity: int):
        if capacity < 1:
            raise ValueError("Cache capacity must be positive")
        self._attention = attention
        head_dim = attention.w_q.shape[1]
        self._keys = np.empty((capacity, head_dim), dtype=attention.w_q.dtype)
        self._values = np.empty_like(self._keys)
        self._length = 0

    @property
    def length(self):
        return self._length

    @property
    def allocated_bytes(self):
        return self._keys.nbytes + self._values.nbytes

    @property
    def used_bytes(self):
        return self._keys[:self._length].nbytes + self._values[:self._length].nbytes

    def append(self, x):
        """Prefill or decode a chunk and return its output and attention weights."""
        q, new_k, new_v = self._attention.project_qkv(x)
        start = self._length
        end = start + q.shape[0]
        if end > self._keys.shape[0]:
            raise ValueError("KV cache capacity exceeded")

        self._keys[start:end] = new_k
        self._values[start:end] = new_v
        result = _causal_attention(q, self._keys[:end], self._values[:end])
        self._length = end
        return result
