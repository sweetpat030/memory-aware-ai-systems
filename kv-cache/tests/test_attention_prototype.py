"""Unit tests for the reused single-head causal self-attention & KV cache prototype.

Adapted from `cxl-aware-kv-cache/tests/python/test_attention.py`
to ensure the baseline reference remains verified inside the standalone repository.
"""

import math
import unittest

import numpy as np

from python.attention_prototype import KVCache, SelfAttention


class SelfAttentionPrototypeTest(unittest.TestCase):
    def setUp(self):
        weight = np.eye(2, dtype=np.float32)
        self.attention = SelfAttention(weight, weight, weight)
        self.x = np.array([[1, 0], [0, 1], [1, 1], [2, 1]], dtype=np.float32)

    def test_prefill_weights_and_output_match_hand_calculation(self):
        output, weights = self.attention.forward(self.x[:2])
        first_weight = 1 / (1 + math.exp(1 / math.sqrt(2)))
        expected = [[1, 0], [first_weight, 1 - first_weight]]

        self.assertEqual(output.shape, (2, 2))
        self.assertEqual(weights.shape, (2, 2))
        np.testing.assert_allclose(weights, expected, atol=1e-7)
        np.testing.assert_allclose(output, expected, atol=1e-7)

    def test_future_input_does_not_change_prefix_outputs(self):
        changed = self.x.copy()
        changed[2:] += 9
        original, _ = self.attention.forward(self.x)
        updated, _ = self.attention.forward(changed)

        np.testing.assert_allclose(updated[:2], original[:2], atol=1e-7)

    def test_projection_shape_with_different_model_and_head_widths(self):
        weight = np.ones((3, 2), dtype=np.float32)
        attention = SelfAttention(weight, weight, weight)
        x = np.ones((4, 3), dtype=np.float32)

        for projection in attention.project_qkv(x):
            self.assertEqual(projection.shape, (4, 2))
        self.assertEqual(attention.forward(x)[0].shape, (4, 2))
        with self.assertRaisesRegex(ValueError, "model_dim"):
            attention.forward(x[:, :2])

    def test_cached_decode_matches_uncached_and_counts_buffer_bytes(self):
        cache = KVCache(self.attention, capacity=6)
        cache.append(self.x[:2])

        for end in (3, 4):
            cached, cached_weights = cache.append(self.x[end - 1:end])
            fresh, fresh_weights = self.attention.forward(self.x[:end])
            self.assertEqual(cached.shape, (1, 2))
            self.assertEqual(cached_weights.shape, (1, end))
            np.testing.assert_allclose(cached, fresh[-1:], atol=1e-7)
            np.testing.assert_allclose(cached_weights, fresh_weights[-1:], atol=1e-7)

        self.assertEqual(cache.length, 4)
        self.assertEqual(cache.used_bytes, 64)
        self.assertEqual(cache.allocated_bytes, 96)

    def test_appended_chunk_uses_the_absolute_query_positions(self):
        cache = KVCache(self.attention, capacity=4)
        cache.append(self.x[:2])
        cached, weights = cache.append(self.x[2:])
        expected, expected_weights = self.attention.forward(self.x)

        self.assertEqual(weights.shape, (2, 4))
        self.assertEqual(weights[0, 3], 0)
        self.assertTrue(np.all(weights[0, :3] > 0))
        np.testing.assert_allclose(cached, expected[2:], atol=1e-7)
        np.testing.assert_allclose(weights, expected_weights[2:], atol=1e-7)

    def test_capacity_error_preserves_existing_cache(self):
        cache = KVCache(self.attention, capacity=3)
        cache.append(self.x[:2])
        with self.assertRaisesRegex(ValueError, "capacity"):
            cache.append(self.x[2:])

        self.assertEqual(cache.length, 2)
        self.assertEqual(cache.used_bytes, 32)
        output, _ = cache.append(self.x[2:3])
        np.testing.assert_allclose(output, self.attention.forward(self.x[:3])[0][-1:], atol=1e-7)
