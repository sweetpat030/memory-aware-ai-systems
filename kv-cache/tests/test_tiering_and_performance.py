"""Hand-verified unit & integration tests for Phases 3, 4, and 5.

Covers:
  - Phase 3: 3-tier memory hierarchy, conservative GPU-PCIe-Host-CXL staging path,
    pipelined overlap, shared-link contention, SPDK clarification.
  - Phase 4: Roofline model, decode cost components, overlap formula, and strict
    non-fabrication of latency when HBM-only capacity is exceeded.
  - Phase 5: Real C++17 `kv_block_manager_cli --replay` end-to-end integration.
"""

from pathlib import Path

import pytest

from python.kv_calculator import ModelKVConfig
from python.memory_tiers import (
    SPDK_CLARIFICATION,
    TransferModelConfig,
    compute_transfer_time_ms,
    default_tier_hierarchy,
)
from python.performance_model import (
    GPUComputeSpec,
    combine_compute_and_transfer_ms,
    estimate_decode_step_cost,
    estimate_prefill_roofline_reference,
    evaluate_roofline,
)
from python.simulator import find_cpp_cli, replay_scenario_cpp
from python.workload_generator import WorkloadScenario, write_replay_trace


def test_hand_calc_transfer_time_dram_and_cxl_staging():
    """Verify exact transfer formula: T = N * setup + bytes / (BW / contention).

    Setup:
      - 1 transfer of 240,000,000 bytes (0.24 GB decimal)
      - Host DRAM PCIe BW = 24 GB/s, setup = 15 us -> 0.015 ms + 10.0 ms = 10.015 ms
      - CXL.mem BW = 16 GB/s, setup = 30 us -> 0.030 ms + 15.0 ms = 15.030 ms
      - Conservative serial HBM <-> CXL via Host staging:
          setup = 15 + 30 = 45 us = 0.045 ms
          payload = 10.0 ms (PCIe) + 15.0 ms (CXL) = 25.0 ms -> total = 25.045 ms
      - Fully pipelined staging (alpha = 1.0):
          setup = 0.045 ms + max(10.0, 15.0) = 15.045 ms
      - Hypothetical direct CXL (requires_host_staging=False):
          0.030 ms + 15.0 ms = 15.030 ms
    """
    hier = default_tier_hierarchy().with_overrides(
        dram_bw_gbps=24.0,
        dram_setup_us=15.0,
        cxl_bw_gbps=16.0,
        cxl_setup_us=30.0,
    )
    payload = 240_000_000  # 0.24 GB decimal for exact hand arithmetic

    t_dram = compute_transfer_time_ms(hier, "HBM", "HostDRAM", payload, num_transfers=1)
    assert t_dram == pytest.approx(10.015, abs=1e-9)

    # 2x shared link contention doubles payload time (setup unchanged)
    t_dram_cont = compute_transfer_time_ms(
        hier,
        "HBM",
        "HostDRAM",
        payload,
        num_transfers=1,
        transfer_cfg=TransferModelConfig(shared_link_contention_factor=2.0),
    )
    assert t_dram_cont == pytest.approx(20.015, abs=1e-9)

    t_cxl_serial = compute_transfer_time_ms(
        hier,
        "HBM",
        "CXL",
        payload,
        num_transfers=1,
        transfer_cfg=TransferModelConfig(requires_host_staging=True, staging_overlap_ratio=0.0),
    )
    assert t_cxl_serial == pytest.approx(25.045, abs=1e-9)

    t_cxl_pipe = compute_transfer_time_ms(
        hier,
        "HBM",
        "CXL",
        payload,
        num_transfers=1,
        transfer_cfg=TransferModelConfig(requires_host_staging=True, staging_overlap_ratio=1.0),
    )
    assert t_cxl_pipe == pytest.approx(15.045, abs=1e-9)

    t_cxl_direct = compute_transfer_time_ms(
        hier,
        "HBM",
        "CXL",
        payload,
        num_transfers=1,
        transfer_cfg=TransferModelConfig(requires_host_staging=False),
    )
    assert t_cxl_direct == pytest.approx(15.030, abs=1e-9)
    assert "NOT a required mechanism" in SPDK_CLARIFICATION


def test_hand_calc_roofline_memory_vs_compute_bound():
    """Peak = 180 TFLOP/s, BW = 900 GB/s -> Ridge = 200 FLOPs/byte."""
    mem_pt = evaluate_roofline(
        flops=10_000.0, bytes_moved=1_000, peak_tflops=180.0, memory_bw_gbps=900.0
    )
    assert mem_pt.ridge_point_flops_per_byte == pytest.approx(200.0)
    assert mem_pt.arithmetic_intensity == pytest.approx(10.0)
    assert mem_pt.attainable_tflops == pytest.approx(9.0)  # 900 GB/s * 10 = 9 TF/s
    assert mem_pt.bottleneck == "Memory-Bound"

    comp_pt = evaluate_roofline(
        flops=400_000.0, bytes_moved=1_000, peak_tflops=180.0, memory_bw_gbps=900.0
    )
    assert comp_pt.arithmetic_intensity == pytest.approx(400.0)
    assert comp_pt.attainable_tflops == pytest.approx(180.0)  # Capped at peak compute
    assert comp_pt.bottleneck == "Compute-Bound"

    # Prefill reference on 8B model @ ctx=2048 should be compute-bound, while decode B=1 is memory-bound
    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=2048,
        batch_size=1,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    hier = default_tier_hierarchy()
    gpu = GPUComputeSpec(effective_peak_tflops=150.0)
    prefill = estimate_prefill_roofline_reference(cfg, hier, gpu)
    decode = estimate_decode_step_cost(cfg, hier, policy="hbm_only", gpu_spec=gpu)
    assert prefill.bottleneck == "Compute-Bound"
    assert decode.roofline_bottleneck == "Memory-Bound"


def test_hbm_only_never_fabricates_latency_when_oom():
    """Exceeding HBM under hbm_only MUST set feasible=False and latency/tps=None."""
    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=8192,
        batch_size=8,  # 8 GiB KV > 7 GiB HBM KV budget
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    hier = default_tier_hierarchy()
    est_hbm = estimate_decode_step_cost(cfg, hier, policy="hbm_only")
    assert est_hbm.feasible is False
    assert est_hbm.infeasible_reason is not None
    assert est_hbm.estimated_decode_step_ms is None
    assert est_hbm.estimated_tokens_per_sec is None
    assert est_hbm.gpu_base_step_time_ms is None

    # Same workload succeeds under hbm_dram with 1 GiB spilled to Host DRAM!
    est_dram = estimate_decode_step_cost(cfg, hier, policy="hbm_dram")
    assert est_dram.feasible is True
    assert est_dram.streaming_required is True
    assert est_dram.dram_kv_resident_bytes == 1 * (1024 ** 3)
    assert est_dram.cxl_kv_resident_bytes == 0
    assert est_dram.estimated_decode_step_ms is not None
    assert est_dram.offload_penalty_ratio is not None and est_dram.offload_penalty_ratio > 1.0
    assert "NOT real vLLM TPOT" in est_dram.disclaimer


def test_overlap_formula_and_cxl_bandwidth_monotonicity():
    assert combine_compute_and_transfer_ms(20.0, 50.0, 0.0) == pytest.approx(70.0)
    assert combine_compute_and_transfer_ms(20.0, 50.0, 1.0) == pytest.approx(50.0)
    assert combine_compute_and_transfer_ms(20.0, 50.0, 0.5) == pytest.approx(50.0)
    assert combine_compute_and_transfer_ms(40.0, 50.0, 0.5) == pytest.approx(65.0)

    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=8192,
        batch_size=16,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    base_hier = default_tier_hierarchy().with_overrides(dram_capacity_gib=5.0)
    latencies = []
    for bw in (4.0, 16.0, 32.0, 128.0):
        est = estimate_decode_step_cost(
            cfg, base_hier.with_overrides(cxl_bw_gbps=bw), policy="hbm_dram_cxl"
        )
        assert est.feasible and est.estimated_decode_step_ms is not None
        latencies.append(est.estimated_decode_step_ms)
    assert latencies[0] > latencies[1] > latencies[2] > latencies[3]


def test_shared_prefix_policy_reduces_stored_kv():
    cfg = ModelKVConfig(
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        context_length=8192,
        batch_size=16,
        dtype="fp16",
        available_hbm_gib=24.0,
        model_weight_size_gib=15.0,
        runtime_overhead_gib=2.0,
    )
    hier = default_tier_hierarchy().with_overrides(dram_capacity_gib=5.0)
    no_prefix = estimate_decode_step_cost(cfg, hier, policy="hbm_dram_cxl")
    with_prefix = estimate_decode_step_cost(
        cfg, hier, policy="hbm_dram_cxl_prefix", shared_prefix_fraction=0.5
    )
    # 16 reqs * 8K = 16 GiB; with 50% shared -> 0.5 GiB shared + 16 * 0.5 GiB = 8.5 GiB!
    assert no_prefix.total_kv_bytes == 16 * (1024 ** 3)
    assert with_prefix.total_kv_bytes == int(8.5 * (1024 ** 3))
    assert with_prefix.cxl_kv_resident_bytes == 0  # Fits inside 7G HBM + 5G DRAM!


def test_cpp_trace_replay_end_to_end_policies(tmp_path: Path):
    """Execute the real compiled C++17 kv_block_manager_cli --replay across all 4 policies."""
    cli = find_cpp_cli()
    scenario = WorkloadScenario(
        key="unit_test_trace",
        title="Tiny Multi-Tier Replay",
        description="6 reqs x 4 blocks = 24 blocks total against 8 HBM + 8 DRAM + 16 CXL",
        block_size_tokens=16,
        bytes_per_block=1024 * 1024,
        hbm_kv_blocks=8,
        dram_blocks=8,
        cxl_blocks=16,
        num_requests=6,
        shared_prefix_tokens=32,  # 2 shared blocks
        unique_prompt_tokens_min=30,  # 2 private blocks (2 tokens slack)
        unique_prompt_tokens_max=30,
        decode_steps_per_req=1,
        seed=7,
    )
    trace = write_replay_trace(scenario, tmp_path / "mini.trace")

    r_hbm = replay_scenario_cpp(cli, trace, "hbm_only")
    r_dram = replay_scenario_cpp(cli, trace, "hbm_dram")
    r_cxl = replay_scenario_cpp(cli, trace, "hbm_dram_cxl")
    r_pfx = replay_scenario_cpp(cli, trace, "hbm_dram_cxl_prefix")

    # 8 HBM blocks / 4 blocks per req = 2 admitted
    assert r_hbm["requests_admitted"] == 2
    assert r_hbm["requests_rejected"] == 4
    # (8 HBM + 8 DRAM) / 4 = 4 admitted
    assert r_dram["requests_admitted"] == 4
    assert r_dram["requests_rejected"] == 2
    # (8 + 8 + 16) = 32 >= 24 -> all 6 admitted, exercising CXL!
    assert r_cxl["requests_admitted"] == 6
    assert r_cxl["requests_rejected"] == 0
    assert r_cxl["peak_cxl_used_blocks"] > 0
    assert r_cxl["manager"]["stats"]["hbm_to_cxl_transfers"] > 0
    # Prefix reuse: 2 shared + 6 * 2 private = 14 blocks <= 16 (HBM+DRAM) -> all 6 admitted, ZERO CXL!
    assert r_pfx["requests_admitted"] == 6
    assert r_pfx["peak_cxl_used_blocks"] == 0
    assert r_pfx["manager"]["stats"]["transferred_bytes"] < r_cxl["manager"]["stats"]["transferred_bytes"]
    # Zero active blocks dropped anywhere
    for res in (r_hbm, r_dram, r_cxl, r_pfx):
        assert res["manager"]["stats"]["active_drop_blocked_count"] == 0
