"""Hand-verified unit tests for Phase 1 KV Cache Calculator.

Every numerical assertion below includes its explicit manual derivation so each
result can be audited independently without trusting the implementation.
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from python.attention_prototype import KVCache, SelfAttention
from python.kv_calculator import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    ModelKVConfig,
    calculate_kv_capacity,
    compare_attention_variants,
    compare_dtypes,
    compute_kv_cache_bytes,
    load_model_config,
    sweep_context_and_batch,
)


def test_hand_calc_1_prototype_single_head_bridge():
    """Hand Calc #1: Toy single-layer single-head FP32 matches KVCache.used_bytes.

    Manual formula:
        2 (K & V) * 1 layer * 1 batch * 4 tokens * 1 kv_head * 2 head_dim * 4 bytes (fp32)
        = 64 bytes.
    """
    cfg = ModelKVConfig(
        name="prototype-single-head",
        num_layers=1,
        num_attention_heads=1,
        num_kv_heads=1,
        head_dim=2,
        context_length=4,
        batch_size=1,
        dtype="fp32",
        available_hbm_gib=1.0,
        model_weight_size_gib=0.0,
        runtime_overhead_gib=0.0,
    )
    report = calculate_kv_capacity(cfg)
    assert report.attention_type == "Single-Head"
    assert report.total_kv_bytes == 64
    assert report.kv_bytes_per_token_per_seq == 16

    # Bridge directly to the reused CPU Attention KV Cache prototype
    w = np.eye(2, dtype=np.float32)
    attn = SelfAttention(w, w, w)
    cache = KVCache(attn, capacity=6)
    cache.append(np.ones((4, 2), dtype=np.float32))
    assert cache.used_bytes == report.total_kv_bytes == 64
    # Contiguous pre-allocation (6 tokens) exceeds theoretical used bytes (4 tokens)
    assert cache.allocated_bytes == 96
    assert cache.allocated_bytes > report.total_kv_bytes


def test_hand_calc_2_llama2_7b_mha_fp16_gib_vs_gb():
    """Hand Calc #2: Llama-2-7B-like MHA, FP16, Batch=1, Context=4096.

    Manual formula:
        2 * 32 layers * 1 batch * 4096 tokens * 32 kv_heads * 128 head_dim * 2 bytes
        = 2 * 32 * 4096 * 32 * 128 * 2
        = 2^1 * 2^5 * 2^12 * 2^5 * 2^7 * 2^1
        = 2^31 bytes = 2,147,483,648 bytes
        = 2.0 GiB (binary, 2^31 / 2^30)
        = 2.147483648 GB (decimal, 2,147,483,648 / 10^9)
    """
    cfg = ModelKVConfig(
        name="llama2-7b-mha",
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=32,
        head_dim=128,
        context_length=4096,
        batch_size=1,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=12.6,
        runtime_overhead_gib=2.0,
    )
    report = calculate_kv_capacity(cfg)
    assert report.attention_type == "MHA"
    assert report.kv_reduction_vs_mha == pytest.approx(1.0)
    assert report.total_kv_bytes == 2_147_483_648
    assert report.total_kv_gib == pytest.approx(2.0, rel=0, abs=1e-12)
    assert report.total_kv_gb == pytest.approx(2.147483648, rel=0, abs=1e-12)
    # Explicitly verify GiB and GB are distinct
    assert report.total_kv_gb > report.total_kv_gib
    assert report.kv_bytes_per_token_per_seq == 524_288  # 512 KiB/token


def test_hand_calc_3_llama3_8b_gqa_fp16_batch4():
    """Hand Calc #3: Llama-3-8B-like GQA (32 Q heads, 8 KV heads), FP16, Batch=4, Context=4096.

    Manual formula:
        Per token per seq = 2 * 32 * 8 * 128 * 2 = 131,072 bytes = 128 KiB
        Per request (4096 tok) = 131,072 * 4096 = 536,870,912 bytes = 0.5 GiB (1/4 of MHA!)
        Total (Batch=4) = 536,870,912 * 4 = 2,147,483,648 bytes = 2.0 GiB
    """
    cfg = ModelKVConfig(
        name="llama3-8b-gqa",
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=4096,
        batch_size=4,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    report = calculate_kv_capacity(cfg)
    assert report.attention_type == "GQA"
    assert report.gqa_group_size == 4
    assert report.kv_reduction_vs_mha == pytest.approx(4.0)
    assert report.kv_bytes_per_token_per_seq == 131_072
    assert report.kv_bytes_per_request == 536_870_912
    assert report.kv_per_request_gib == pytest.approx(0.5, abs=1e-12)
    assert report.total_kv_bytes == 2_147_483_648
    assert report.total_kv_gib == pytest.approx(2.0, abs=1e-12)


def test_hand_calc_4_mqa_precision_comparison_and_int8_caveat():
    """Hand Calc #4: MQA (32 Q heads, 1 KV head), Context=8192, Batch=1 across FP32/FP16/BF16/INT8.

    Manual formula (base elements = 2 * 32 * 1 * 8192 * 1 * 128 = 67,108,864 elements):
        INT8 (1 B) =  67,108,864 B = 0.0625 GiB = 64 MiB
        FP16 (2 B) = 134,217,728 B = 0.1250 GiB = 128 MiB
        BF16 (2 B) = 134,217,728 B = 0.1250 GiB = 128 MiB
        FP32 (4 B) = 268,435,456 B = 0.2500 GiB = 256 MiB
    """
    base = ModelKVConfig(
        name="mqa-precision-test",
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=1,
        head_dim=128,
        context_length=8192,
        batch_size=1,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=14.0,
        runtime_overhead_gib=2.0,
    )
    reports = compare_dtypes(base)

    assert reports["int8"].attention_type == "MQA"
    assert reports["int8"].kv_reduction_vs_mha == pytest.approx(32.0)
    assert reports["int8"].total_kv_bytes == 67_108_864
    assert reports["int8"].total_kv_gib == pytest.approx(0.0625, abs=1e-12)
    assert reports["int8"].quantization_metadata_note is not None
    assert "metadata" in reports["int8"].quantization_metadata_note.lower()

    assert reports["fp16"].total_kv_bytes == 134_217_728
    assert reports["bf16"].total_kv_bytes == 134_217_728
    assert reports["fp16"].quantization_metadata_note is None
    assert reports["bf16"].quantization_metadata_note is None

    assert reports["fp32"].total_kv_bytes == 268_435_456
    assert reports["fp32"].total_kv_gib == pytest.approx(0.25, abs=1e-12)


def test_hand_calc_5_hbm_budget_and_max_concurrent_requests():
    """Hand Calc #5: Separate model weights + overhead from KV budget on 24 GiB HBM.

    Manual derivation:
        Available HBM    = 24.0 GiB
        Model Weights    = 15.0 GiB
        Runtime Overhead =  2.0 GiB
        => KV Budget     =  7.0 GiB = 7 * 1,073,741,824 = 7,516,192,768 bytes

        Llama-3-8B GQA FP16 @ Context=4096 -> 0.5 GiB per request
        => max_concurrent_requests = floor(7.0 / 0.5) = 14 requests.
        At batch=14 -> total required = 15 + 2 + 7 = 24.0 GiB (fits = True, occ = 100%)
        At batch=15 -> total required = 15 + 2 + 7.5 = 24.5 GiB (fits = False)
        At batch=4  -> max_supported_context_length = floor(7.0 GiB / (4 * 128 KiB))
                       = 7,516,192,768 // 524,288 = 14,336 tokens.
    """
    cfg_fit = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=4096,
        batch_size=14,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    rep_fit = calculate_kv_capacity(cfg_fit)
    assert rep_fit.kv_budget_bytes == 7 * BYTES_PER_GIB
    assert rep_fit.max_concurrent_requests == 14
    assert rep_fit.fits_in_hbm is True
    assert rep_fit.hbm_occupancy_ratio == pytest.approx(1.0, abs=1e-12)

    cfg_oom = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=4096,
        batch_size=15,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    rep_oom = calculate_kv_capacity(cfg_oom)
    assert rep_oom.fits_in_hbm is False
    assert rep_oom.total_required_hbm_gib == pytest.approx(24.5, abs=1e-12)

    cfg_b4 = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=4096,
        batch_size=4,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    rep_b4 = calculate_kv_capacity(cfg_b4)
    assert rep_b4.max_supported_context_length == 14_336


def test_hand_calc_6_paged_block_allocation_fragmentation():
    """Hand Calc #6: Theoretical KV bytes vs Paged Block Allocation (block_size=16).

    Manual derivation:
        context_length = 17 tokens, block_size_tokens = 16
        => blocks_per_request = ceil(17 / 16) = 2 blocks = 32 allocated token slots
        => wasted slots = 32 - 17 = 15 tokens
        => internal_fragmentation_ratio = 15 / 32 = 0.46875 (46.875%)
    """
    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=17,
        batch_size=2,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
        block_size_tokens=16,
    )
    rep = calculate_kv_capacity(cfg)
    assert rep.blocks_per_request == 2
    assert rep.total_kv_bytes == 2 * 17 * 131_072
    assert rep.total_allocated_kv_bytes == 2 * 32 * 131_072
    assert rep.internal_fragmentation_bytes == 2 * 15 * 131_072
    assert rep.internal_fragmentation_ratio == pytest.approx(15 / 32, abs=1e-12)


def test_attention_heads_never_conflated_with_kv_heads():
    """Changing num_attention_heads while holding num_kv_heads fixed must NOT alter KV bytes."""
    cfg_16q = ModelKVConfig(
        num_layers=32,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=128,
        context_length=2048,
        batch_size=2,
    )
    cfg_32q = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=2048,
        batch_size=2,
    )
    rep_16 = calculate_kv_capacity(cfg_16q)
    rep_32 = calculate_kv_capacity(cfg_32q)
    assert rep_16.total_kv_bytes == rep_32.total_kv_bytes
    assert rep_16.kv_reduction_vs_mha == pytest.approx(2.0)
    assert rep_32.kv_reduction_vs_mha == pytest.approx(4.0)

    with pytest.raises(ValueError, match="cannot exceed"):
        ModelKVConfig(
            num_layers=32, num_attention_heads=8, num_kv_heads=16, head_dim=128, context_length=512
        )
    with pytest.raises(ValueError, match="divisible"):
        ModelKVConfig(
            num_layers=32, num_attention_heads=32, num_kv_heads=6, head_dim=128, context_length=512
        )


def test_compare_attention_variants_exact_ratios():
    """Verify MHA : GQA(8) : MQA(1) = 32 : 8 : 1 KV cache ratio for 32 attention heads."""
    base = ModelKVConfig(
        name="32h-test",
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=4096,
        batch_size=1,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    comp = compare_attention_variants(base, gqa_kv_heads=8)
    assert comp["MHA"].total_kv_bytes == 4 * comp["GQA"].total_kv_bytes
    assert comp["MHA"].total_kv_bytes == 32 * comp["MQA"].total_kv_bytes
    assert comp["GQA"].total_kv_bytes == 8 * comp["MQA"].total_kv_bytes


def test_negative_kv_budget_handled_cleanly():
    """If model weights + overhead exceed HBM, max_concurrent_requests must clamp to 0."""
    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=1024,
        batch_size=1,
        dtype="fp16",
        available_hbm_gib=16.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    rep = calculate_kv_capacity(cfg)
    assert rep.kv_budget_bytes < 0
    assert rep.fits_in_hbm is False
    assert rep.kv_budget_occupancy_ratio is None
    assert rep.max_concurrent_requests == 0
    assert rep.max_concurrent_requests_allocated == 0
    assert rep.max_supported_context_length == 0


def test_config_loading_sweep_and_cli_smoke():
    """Load configs/model_config.json, verify sweep monotonicity, and test CLI execution."""
    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "configs" / "model_config.json"
    cfg = load_model_config(cfg_path, "llama3_8b_gqa_24g")
    reports = sweep_context_and_batch(cfg, (512, 2048, 8192), (1, 4))
    assert len(reports) == 6
    assert reports[0].result_type == "Analytical Estimate"
    # Increasing context length strictly increases KV cache bytes for fixed batch
    b1_sizes = [r.total_kv_bytes for r in reports if r.batch_size == 1]
    assert b1_sizes == sorted(b1_sizes) and len(set(b1_sizes)) == 3

    # CLI smoke test
    proc = subprocess.run(
        [sys.executable, "-m", "python.kv_calculator", "--compare-attention"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MHA" in proc.stdout and "GQA" in proc.stdout and "MQA" in proc.stdout

    # Check direct formula validation errors
    with pytest.raises(ValueError):
        compute_kv_cache_bytes(0, 1, 512, 8, 128, 2)
    assert BYTES_PER_GIB == 1_073_741_824
    assert BYTES_PER_GB == 1_000_000_000
