"""Phase 5: End-to-End CXL-Aware KV Cache Simulator & Experiment Runner (Exp A-D).

Integrates:
  - Phase 1: KV Cache Calculator (`python/kv_calculator.py`)
  - Phase 2: Real C++17 `KVBlockManager` via CLI trace replay (`kv_block_manager_cli --replay`)
  - Phase 3: 3-Tier Logical Memory Hierarchy (`python/memory_tiers.py`)
  - Phase 4: Analytical Roofline & Decode Cost Model (`python/performance_model.py`)

Outputs strictly labeled CSV and JSON datasets under `results/simulated/`:
  - `exp_a_context_sweep.{csv,json}`       [Analytical Estimate]
  - `exp_b_batch_sweep.{csv,json}`         [Analytical Estimate]
  - `exp_c_cxl_bw_latency_sweep.{csv,json}`[Analytical Estimate]
  - `exp_c_breakeven_summary.json`         [Analytical Estimate]
  - `exp_d_policy_comparison.{csv,json}`   [Simulated Result via C++17 KVBlockManager]
  - `roofline_points.{csv,json}`           [Analytical Estimate]
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from typing import Any, Optional, Sequence

from python.kv_calculator import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    ModelKVConfig,
    calculate_kv_capacity,
    load_model_config,
)
from python.memory_tiers import (
    TierHierarchy,
    TransferModelConfig,
    compute_transfer_time_ms,
    load_tier_hierarchy,
)
from python.performance_model import (
    DECODE_MODEL_DISCLAIMER,
    GPUComputeSpec,
    combine_compute_and_transfer_ms,
    estimate_decode_flops,
    estimate_decode_step_cost,
    estimate_prefill_roofline_reference,
    evaluate_roofline,
)
from python.workload_generator import (
    WorkloadScenario,
    default_policy_scenarios,
    write_replay_trace,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_CFG = REPO_ROOT / "configs" / "model_config.json"
DEFAULT_TIER_CFG = REPO_ROOT / "configs" / "memory_tiers.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "simulated"

CONTEXT_LENGTHS = (512, 2048, 8192, 32768, 131072)
BATCH_SIZES = (1, 2, 4, 8, 16, 32)
CXL_BANDWIDTHS_GBPS = (4.0, 8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0)
CXL_SETUP_LATENCIES_US = (5.0, 30.0, 100.0)
POLICIES = ("hbm_only", "hbm_dram", "hbm_dram_cxl", "hbm_dram_cxl_prefix")


def find_cpp_cli(repo_root: Path = REPO_ROOT) -> Path:
    candidates = [
        repo_root / "build" / "Release" / "kv_block_manager_cli.exe",
        repo_root / "build" / "kv_block_manager_cli.exe",
        repo_root / "build" / "kv_block_manager_cli",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Compiled `kv_block_manager_cli` binary not found. Build C++17 targets with CMake first."
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --- Experiment A: Context Length Sweep ---
def run_experiment_a(
    base_model: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: GPUComputeSpec,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Sweep context lengths 512..131072 across attention variants and tier policies."""
    rows: list[dict[str, Any]] = []
    variants = (
        ("MHA", base_model.num_attention_heads),
        ("GQA", base_model.num_kv_heads),
        ("MQA", 1),
    )
    # Use a 16 GiB per-GPU DRAM KV quota + 256 GiB CXL so CXL spill is visible cleanly at long context.
    hier = hierarchy.with_overrides(dram_capacity_gib=16.0, cxl_capacity_gib=256.0)

    for variant_label, kv_heads in variants:
        for batch in (1, 4):
            for ctx in CONTEXT_LENGTHS:
                cfg = replace(
                    base_model,
                    num_kv_heads=kv_heads,
                    context_length=ctx,
                    batch_size=batch,
                    name=f"{base_model.name} [{variant_label}]",
                )
                cap = calculate_kv_capacity(cfg)
                hbm_only_est = estimate_decode_step_cost(
                    cfg, hier, policy="hbm_only", gpu_spec=gpu_spec
                )
                dram_est = estimate_decode_step_cost(
                    cfg, hier, policy="hbm_dram", gpu_spec=gpu_spec
                )
                cxl_est = estimate_decode_step_cost(
                    cfg, hier, policy="hbm_dram_cxl", gpu_spec=gpu_spec
                )

                max_ctx_hbm = cap.max_supported_context_length
                max_ctx_dram = hier.total_kv_capacity_bytes("hbm_dram", cap.kv_budget_bytes) // (
                    batch * cap.kv_bytes_per_token_per_seq
                )
                max_ctx_cxl = hier.total_kv_capacity_bytes(
                    "hbm_dram_cxl", cap.kv_budget_bytes
                ) // (batch * cap.kv_bytes_per_token_per_seq)

                rows.append(
                    {
                        "result_type": "Analytical Estimate",
                        "attention_variant": variant_label,
                        "num_kv_heads": kv_heads,
                        "batch_size": batch,
                        "context_length": ctx,
                        "kv_cache_bytes": cap.total_kv_bytes,
                        "kv_cache_gib": round(cap.total_kv_gib, 6),
                        "kv_cache_gb": round(cap.total_kv_gb, 6),
                        "hbm_kv_budget_gib": round(cap.kv_budget_gib, 4),
                        "hbm_occupancy_pct": round(cap.hbm_occupancy_ratio * 100.0, 2),
                        "decode_hbm_traffic_gib": round(
                            hbm_only_est.total_hbm_bytes / BYTES_PER_GIB, 6
                        ),
                        "fits_hbm_only": hbm_only_est.feasible,
                        "fits_hbm_dram_16g": dram_est.feasible,
                        "fits_hbm_dram_cxl": cxl_est.feasible,
                        "max_ctx_hbm_only": max_ctx_hbm,
                        "max_ctx_hbm_dram_16g": max_ctx_dram,
                        "max_ctx_hbm_dram_cxl": max_ctx_cxl,
                        "est_step_ms_hbm_only": (
                            None
                            if hbm_only_est.estimated_decode_step_ms is None
                            else round(hbm_only_est.estimated_decode_step_ms, 3)
                        ),
                        "est_step_ms_hbm_dram": (
                            None
                            if dram_est.estimated_decode_step_ms is None
                            else round(dram_est.estimated_decode_step_ms, 3)
                        ),
                        "est_step_ms_hbm_dram_cxl": (
                            None
                            if cxl_est.estimated_decode_step_ms is None
                            else round(cxl_est.estimated_decode_step_ms, 3)
                        ),
                    }
                )

    _write_csv(out_dir / "exp_a_context_sweep.csv", rows)
    _write_json(
        out_dir / "exp_a_context_sweep.json",
        {
            "experiment": "Experiment A: Context Length Sweep",
            "result_type": "Analytical Estimate",
            "model_base": base_model.name,
            "dram_quota_gib": 16.0,
            "cxl_quota_gib": 256.0,
            "disclaimer": DECODE_MODEL_DISCLAIMER,
            "rows": rows,
        },
    )
    return rows


# --- Experiment B: Batch Size Sweep ---
def run_experiment_b(
    base_model: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: GPUComputeSpec,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Sweep batch sizes 1..32 across policies at context=4096 and context=8192."""
    rows: list[dict[str, Any]] = []
    # Constrained per-GPU Host DRAM quota = 16 GiB so batch=32 @ 8192 (32 GiB KV) spills into CXL.
    hier = hierarchy.with_overrides(dram_capacity_gib=16.0, cxl_capacity_gib=256.0)
    t_cfg_serial = TransferModelConfig(requires_host_staging=True, compute_transfer_overlap_ratio=0.0)

    for ctx in (4096, 8192):
        for batch in BATCH_SIZES:
            cfg = replace(base_model, context_length=ctx, batch_size=batch)
            cap = calculate_kv_capacity(cfg)
            for pol in ("hbm_only", "hbm_dram", "hbm_dram_cxl"):
                est = estimate_decode_step_cost(
                    cfg,
                    hier,
                    policy=pol,
                    gpu_spec=gpu_spec,
                    transfer_cfg=t_cfg_serial,
                )
                max_reqs_policy = (
                    hier.total_kv_capacity_bytes(pol, cap.kv_budget_bytes) // cap.kv_bytes_per_request
                )
                rows.append(
                    {
                        "result_type": "Analytical Estimate",
                        "context_length": ctx,
                        "batch_size": batch,
                        "policy": pol,
                        "feasible": est.feasible,
                        "streaming_required": est.streaming_required,
                        "weights_gib": round(cap.model_weight_gib, 3),
                        "overhead_gib": round(cap.runtime_overhead_gib, 3),
                        "total_kv_gib": round(est.total_kv_bytes / BYTES_PER_GIB, 4),
                        "hbm_kv_gib": round(est.hbm_kv_resident_bytes / BYTES_PER_GIB, 4),
                        "dram_kv_gib": round(est.dram_kv_resident_bytes / BYTES_PER_GIB, 4),
                        "cxl_kv_gib": round(est.cxl_kv_resident_bytes / BYTES_PER_GIB, 4),
                        "hbm_occupancy_pct": round(est.hbm_occupancy_ratio * 100.0, 2),
                        "dram_occupancy_pct": round(est.dram_occupancy_ratio * 100.0, 2),
                        "cxl_occupancy_pct": round(est.cxl_occupancy_ratio * 100.0, 2),
                        "max_supported_concurrency": max_reqs_policy,
                        "roofline_ai": round(est.roofline_ai_flops_per_byte, 3),
                        "roofline_bottleneck": est.roofline_bottleneck,
                        "gpu_base_ms": (
                            None
                            if est.gpu_base_step_time_ms is None
                            else round(est.gpu_base_step_time_ms, 3)
                        ),
                        "transfer_ms": (
                            None
                            if est.total_transfer_time_ms is None
                            else round(est.total_transfer_time_ms, 3)
                        ),
                        "est_decode_step_ms": (
                            None
                            if est.estimated_decode_step_ms is None
                            else round(est.estimated_decode_step_ms, 3)
                        ),
                        "offload_penalty_x": (
                            None
                            if est.offload_penalty_ratio is None
                            else round(est.offload_penalty_ratio, 3)
                        ),
                        "est_tokens_per_sec": (
                            None
                            if est.estimated_tokens_per_sec is None
                            else round(est.estimated_tokens_per_sec, 2)
                        ),
                    }
                )

    _write_csv(out_dir / "exp_b_batch_sweep.csv", rows)
    _write_json(
        out_dir / "exp_b_batch_sweep.json",
        {
            "experiment": "Experiment B: Batch Size Sweep",
            "result_type": "Analytical Estimate",
            "model_base": base_model.name,
            "dram_quota_gib": 16.0,
            "cxl_quota_gib": 256.0,
            "transfer_mode": "conservative host-staged serial (overlap=0.0)",
            "disclaimer": DECODE_MODEL_DISCLAIMER,
            "rows": rows,
        },
    )
    return rows


# --- Experiment C: Assumed CXL Bandwidth & Latency Sweep + Break-Even ---
def run_experiment_c(
    base_model: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: GPUComputeSpec,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sweep assumed CXL effective BW & setup latency; compute explicit break-even boundaries."""
    # Reference CXL-spill workload: Llama-3-8B GQA FP16, ctx=8192, batch=16 -> 16 GiB KV
    # With 7 GiB HBM KV + 5 GiB Host DRAM quota -> 4 GiB spilled into CXL Type 3!
    cfg_small_spill = replace(base_model, context_length=8192, batch_size=16)
    hier_base = hierarchy.with_overrides(dram_capacity_gib=5.0, cxl_capacity_gib=256.0)

    # Ideal HBM-resident reference (hypothetical 32 GiB HBM fitting all 16 GiB KV in HBM)
    ideal_hbm_cfg = replace(cfg_small_spill, available_hbm_gib=40.0)
    ideal_est = estimate_decode_step_cost(
        ideal_hbm_cfg,
        hier_base.with_overrides(hbm_capacity_gib=40.0),
        policy="hbm_only",
        gpu_spec=gpu_spec,
    )
    ideal_ms = ideal_est.estimated_decode_step_ms or 0.0

    # Max HBM-only concurrency on 24 GiB HBM at ctx=8192 is batch=7 (7 GiB KV)
    hbm_only_b7_cfg = replace(base_model, context_length=8192, batch_size=7)
    hbm_only_b7_est = estimate_decode_step_cost(
        hbm_only_b7_cfg, hier_base, policy="hbm_only", gpu_spec=gpu_spec
    )
    hbm_only_max_tps = hbm_only_b7_est.estimated_tokens_per_sec or 0.0

    modes = (
        (
            "host_staged_serial",
            "Conservative Host-Staged (Serial PCIe + CXL.mem)",
            TransferModelConfig(
                requires_host_staging=True,
                staging_overlap_ratio=0.0,
                compute_transfer_overlap_ratio=0.0,
            ),
        ),
        (
            "host_staged_pipelined",
            "Host-Staged Pipelined (80% Staging Overlap, 50% Compute Overlap)",
            TransferModelConfig(
                requires_host_staging=True,
                staging_overlap_ratio=0.8,
                compute_transfer_overlap_ratio=0.5,
            ),
        ),
        (
            "hypothetical_direct_cxl",
            "Hypothetical Direct CXL (Sensitivity Only - No Host Staging)",
            TransferModelConfig(
                requires_host_staging=False,
                staging_overlap_ratio=0.0,
                compute_transfer_overlap_ratio=0.5,
            ),
        ),
    )

    rows: list[dict[str, Any]] = []
    for mode_key, mode_label, t_cfg in modes:
        for setup_us in CXL_SETUP_LATENCIES_US:
            for cxl_bw in CXL_BANDWIDTHS_GBPS:
                h = hier_base.with_overrides(cxl_bw_gbps=cxl_bw, cxl_setup_us=setup_us)
                est = estimate_decode_step_cost(
                    cfg_small_spill,
                    h,
                    policy="hbm_dram_cxl",
                    gpu_spec=gpu_spec,
                    transfer_cfg=t_cfg,
                )
                step_ms = est.estimated_decode_step_ms or 0.0
                cxl_xfer_ms = est.cxl_transfer_time_ms or 0.0
                dram_xfer_ms = est.dram_transfer_time_ms or 0.0
                total_xfer_ms = est.total_transfer_time_ms or 0.0
                tps = est.estimated_tokens_per_sec or 0.0
                rows.append(
                    {
                        "result_type": "Analytical Estimate (Assumed CXL Sweep)",
                        "workload": "Llama3-8B-GQA ctx=8192 batch=16 (7G HBM + 5G DRAM + 4G CXL)",
                        "transfer_mode": mode_key,
                        "transfer_mode_label": mode_label,
                        "assumed_cxl_bw_gbps": cxl_bw,
                        "assumed_cxl_setup_us": setup_us,
                        "pcie_dram_bw_gbps": h.host_dram.effective_bandwidth_gbps,
                        "cxl_resident_gib": round(est.cxl_kv_resident_bytes / BYTES_PER_GIB, 3),
                        "dram_resident_gib": round(est.dram_kv_resident_bytes / BYTES_PER_GIB, 3),
                        "gpu_base_ms": round(est.gpu_base_step_time_ms or 0.0, 3),
                        "dram_transfer_ms": round(dram_xfer_ms, 3),
                        "cxl_transfer_ms": round(cxl_xfer_ms, 3),
                        "total_transfer_ms": round(total_xfer_ms, 3),
                        "est_decode_step_ms": round(step_ms, 3),
                        "offload_penalty_x": round(step_ms / ideal_ms, 3) if ideal_ms > 0 else 1.0,
                        "est_tokens_per_sec": round(tps, 2),
                        "beats_hbm_only_b7_throughput": tps >= hbm_only_max_tps,
                        "meets_400ms_slo": step_ms <= 400.0,
                        "meets_600ms_slo": step_ms <= 600.0,
                    }
                )

    # Also compute analytical break-even summaries with explicit objective definitions.
    def _first_bw_meeting(mode_key: str, setup_us: float, max_ms: float) -> Optional[float]:
        for r in rows:
            if (
                r["transfer_mode"] == mode_key
                and r["assumed_cxl_setup_us"] == setup_us
                and r["est_decode_step_ms"] <= max_ms
            ):
                return float(r["assumed_cxl_bw_gbps"])
        return None

    # Pure closed-form bandwidth needed for 1 GiB CXL reload to match a target latency budget.
    breakeven = {
        "result_type": "Analytical Estimate",
        "workload_context": "Llama-3-8B GQA FP16, ctx=8192, batch=16 (16 GiB KV: 7 GiB HBM + 5 GiB DRAM + 4 GiB CXL)",
        "ideal_all_hbm_step_ms": round(ideal_ms, 3),
        "hbm_only_max_feasible_batch_on_24g": 7,
        "hbm_only_b7_step_ms": round(hbm_only_b7_est.estimated_decode_step_ms or 0.0, 3),
        "hbm_only_b7_throughput_tok_s": round(hbm_only_max_tps, 2),
        "definitions": {
            "obj_1_pcie_staging_saturation": (
                "Under conservative host-staged topology, CXL link stops being the slower hop "
                "once assumed_cxl_bw_gbps >= pcie_dram_bw_gbps (24.0 GB/s). Beyond 24 GB/s, "
                "PCIe DMA caps pipelined GPU<->CXL speed."
            ),
            "obj_2_latency_slo_500ms_at_30us_setup": {
                "host_staged_serial_min_cxl_bw_gbps": _first_bw_meeting("host_staged_serial", 30.0, 500.0),
                "host_staged_pipelined_min_cxl_bw_gbps": _first_bw_meeting("host_staged_pipelined", 30.0, 500.0),
                "hypothetical_direct_cxl_min_cxl_bw_gbps": _first_bw_meeting("hypothetical_direct_cxl", 30.0, 500.0),
            },
            "obj_3_latency_slo_600ms_at_30us_setup": {
                "host_staged_serial_min_cxl_bw_gbps": _first_bw_meeting("host_staged_serial", 30.0, 600.0),
                "host_staged_pipelined_min_cxl_bw_gbps": _first_bw_meeting("host_staged_pipelined", 30.0, 600.0),
                "hypothetical_direct_cxl_min_cxl_bw_gbps": _first_bw_meeting("hypothetical_direct_cxl", 30.0, 600.0),
            },
            "obj_4_throughput_vs_hbm_only_b7": (
                "For full-attention per-step reload of 9 GiB offloaded KV (5 GiB DRAM + 4 GiB CXL), "
                f"HBM-only at batch=7 achieves {hbm_only_max_tps:.2f} tok/s ({hbm_only_b7_est.estimated_decode_step_ms:.2f} ms/step). "
                "Batch=16 with 9 GiB reloaded per step requires step_ms <= "
                f"{16.0 / hbm_only_max_tps * 1000.0:.2f} ms to match HBM-only throughput -> "
                "meaning PCIe/CXL effective BW would need to exceed ~180+ GB/s to beat HBM-only throughput on full-attention decode! "
                "Therefore CXL expansion improves *capacity / concurrency / context reach*, NOT raw token throughput under slow PCIe."
            ),
        },
    }

    _write_csv(out_dir / "exp_c_cxl_bw_latency_sweep.csv", rows)
    _write_json(
        out_dir / "exp_c_cxl_bw_latency_sweep.json",
        {
            "experiment": "Experiment C: Assumed CXL Bandwidth & Latency Sweep",
            "result_type": "Analytical Estimate",
            "disclaimer": DECODE_MODEL_DISCLAIMER,
            "rows": rows,
        },
    )
    _write_json(out_dir / "exp_c_breakeven_summary.json", breakeven)
    return rows, breakeven


# --- Experiment D: Policy Comparison via Real C++17 KVBlockManager Replay ---
def replay_scenario_cpp(
    cpp_cli: Path,
    trace_path: Path,
    policy: str,
) -> dict[str, Any]:
    """Invoke the compiled C++17 KVBlockManager trace replayer and parse JSON stats."""
    proc = subprocess.run(
        [str(cpp_cli), "--replay", str(trace_path), "--policy", policy],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_experiment_d(
    base_model: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: GPUComputeSpec,
    out_dir: Path,
    cpp_cli: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Compare Policies A/B/C/D across 3 serving scenarios using real C++17 KVBlockManager."""
    cli_path = cpp_cli or find_cpp_cli()
    cap_ref = calculate_kv_capacity(base_model)
    scenarios: list[WorkloadScenario] = default_policy_scenarios(
        bytes_per_token=cap_ref.kv_bytes_per_token_per_seq
    )
    t_cfg = TransferModelConfig(
        requires_host_staging=True,
        staging_overlap_ratio=0.0,
        compute_transfer_overlap_ratio=0.0,
    )
    trace_dir = out_dir / "traces"
    rows: list[dict[str, Any]] = []

    for sc in scenarios:
        trace_file = write_replay_trace(sc, trace_dir / f"{sc.key}.trace")
        bpb = sc.bytes_per_block
        hier_sc = hierarchy.with_overrides(
            dram_capacity_gib=(sc.dram_blocks * bpb) / BYTES_PER_GIB,
            cxl_capacity_gib=(sc.cxl_blocks * bpb) / BYTES_PER_GIB,
        )

        for pol in POLICIES:
            rep = replay_scenario_cpp(cli_path, trace_file, pol)
            mgr = rep["manager"]
            st = mgr["stats"]
            tiers = mgr["tiers"]
            frag = mgr["fragmentation"]

            hbm_t = tiers["HBM"]
            dram_t = tiers["HostDRAM"]
            cxl_t = tiers["CXL"]

            allocated_blocks = hbm_t["used_blocks"] + dram_t["used_blocks"] + cxl_t["used_blocks"]
            allocated_kv_bytes = allocated_blocks * bpb

            # Safety invariant check: zero active blocks may ever be dropped!
            assert st["active_drop_blocked_count"] == 0, "Unexpected active drop attempt"

            # Convert exact C++ directional block transfers into analytical migration times (ms).
            h2d = st["hbm_to_dram_transfers"]
            d2h = st["dram_to_hbm_transfers"]
            h2c = st["hbm_to_cxl_transfers"]
            c2h = st["cxl_to_hbm_transfers"]
            d2c = st["dram_to_cxl_transfers"]
            c2d = st["cxl_to_dram_transfers"]

            t_dram_ms = compute_transfer_time_ms(
                hier_sc, "HBM", "HostDRAM", (h2d + d2h) * bpb, h2d + d2h, t_cfg
            )
            t_cxl_hbm_ms = compute_transfer_time_ms(
                hier_sc, "HBM", "CXL", (h2c + c2h) * bpb, h2c + c2h, t_cfg
            )
            t_cxl_dram_ms = compute_transfer_time_ms(
                hier_sc, "HostDRAM", "CXL", (d2c + c2d) * bpb, d2c + c2d, t_cfg
            )
            total_xfer_ms = t_dram_ms + t_cxl_hbm_ms + t_cxl_dram_ms

            admitted = int(rep["requests_admitted"])
            decode_exec = int(rep["decode_steps_executed"])
            avg_ctx = sc.shared_prefix_tokens + (
                (sc.unique_prompt_tokens_min + sc.unique_prompt_tokens_max) // 2
            )

            # Estimate GPU base time for the executed per-sequence decode steps.
            # Note: C++ replay runs sequential `DECODE_STEP <sid> 1` rounds across admitted reqs.
            if admitted > 0 and decode_exec > 0:
                per_seq_cfg = replace(base_model, context_length=avg_ctx, batch_size=1)
                per_seq_cap = calculate_kv_capacity(per_seq_cfg)
                flops_1 = estimate_decode_flops(
                    per_seq_cfg, per_seq_cap.model_weight_bytes, gpu_spec.weight_bytes_per_param
                )
                bytes_1 = (
                    per_seq_cap.model_weight_bytes
                    + per_seq_cap.total_kv_bytes
                    + per_seq_cap.kv_bytes_per_token_per_seq
                )
                hbm_ms_1 = (bytes_1 / (hier_sc.hbm.effective_bandwidth_gbps * 1e9)) * 1_000.0
                comp_ms_1 = (flops_1 / (gpu_spec.effective_peak_tflops * 1e12)) * 1_000.0
                # Weight read amortized per batch wave of `admitted` requests:
                num_rounds = sc.decode_steps_per_req
                batch_cfg = replace(base_model, context_length=avg_ctx, batch_size=admitted)
                batch_cap = calculate_kv_capacity(batch_cfg)
                batch_flops = estimate_decode_flops(
                    batch_cfg, batch_cap.model_weight_bytes, gpu_spec.weight_bytes_per_param
                )
                batch_hbm_bytes = (
                    batch_cap.model_weight_bytes
                    + batch_cap.total_kv_bytes
                    + batch_cap.kv_bytes_per_token_per_seq * admitted
                )
                gpu_round_ms = max(
                    (batch_hbm_bytes / (hier_sc.hbm.effective_bandwidth_gbps * 1e9)) * 1_000.0,
                    (batch_flops / (gpu_spec.effective_peak_tflops * 1e12)) * 1_000.0,
                )
                total_gpu_decode_ms = gpu_round_ms * num_rounds
                total_sim_ms = combine_compute_and_transfer_ms(
                    total_gpu_decode_ms, total_xfer_ms, t_cfg.compute_transfer_overlap_ratio
                )
                est_ms_per_token = total_sim_ms / decode_exec
                est_round_latency_ms = total_sim_ms / num_rounds
                est_tokens_per_sec = decode_exec / (total_sim_ms / 1_000.0)
                _ = (hbm_ms_1, comp_ms_1)
            else:
                total_gpu_decode_ms = None
                est_round_latency_ms = None
                est_ms_per_token = None
                est_tokens_per_sec = None

            total_policy_blocks = (
                hbm_t["total_blocks"] + dram_t["total_blocks"] + cxl_t["total_blocks"]
            )
            supported_ctx_b1 = total_policy_blocks * sc.block_size_tokens

            rows.append(
                {
                    "result_type": "Simulated Result (C++17 KVBlockManager Replay)",
                    "scenario_key": sc.key,
                    "scenario_title": sc.title,
                    "policy": pol,
                    "requests_submitted": rep["requests_submitted"],
                    "requests_admitted": admitted,
                    "requests_rejected": rep["requests_rejected"],
                    "all_requests_admitted": rep["requests_rejected"] == 0,
                    "decode_steps_executed": decode_exec,
                    "decode_steps_failed": rep["decode_steps_failed"],
                    "allocated_kv_bytes": allocated_kv_bytes,
                    "allocated_kv_gib": round(allocated_kv_bytes / BYTES_PER_GIB, 4),
                    "allocated_kv_gb": round(allocated_kv_bytes / BYTES_PER_GB, 4),
                    "hbm_used_blocks": hbm_t["used_blocks"],
                    "hbm_total_blocks": hbm_t["total_blocks"],
                    "hbm_kv_occupancy_pct": round(
                        (hbm_t["used_blocks"] / hbm_t["total_blocks"] * 100.0)
                        if hbm_t["total_blocks"] > 0
                        else 0.0,
                        2,
                    ),
                    "dram_used_blocks": dram_t["used_blocks"],
                    "dram_total_blocks": dram_t["total_blocks"],
                    "dram_occupancy_pct": round(
                        (dram_t["used_blocks"] / dram_t["total_blocks"] * 100.0)
                        if dram_t["total_blocks"] > 0
                        else 0.0,
                        2,
                    ),
                    "cxl_used_blocks": cxl_t["used_blocks"],
                    "cxl_total_blocks": cxl_t["total_blocks"],
                    "cxl_occupancy_pct": round(
                        (cxl_t["used_blocks"] / cxl_t["total_blocks"] * 100.0)
                        if cxl_t["total_blocks"] > 0
                        else 0.0,
                        2,
                    ),
                    "peak_hbm_blocks": rep["peak_hbm_used_blocks"],
                    "peak_dram_blocks": rep["peak_dram_used_blocks"],
                    "peak_cxl_blocks": rep["peak_cxl_used_blocks"],
                    "internal_frag_pct": round(frag["internal_fragmentation_ratio"] * 100.0, 3),
                    "transferred_bytes": st["transferred_bytes"],
                    "transferred_gib": round(st["transferred_bytes"] / BYTES_PER_GIB, 4),
                    "offload_count": st["offload_count"],
                    "reload_count": st["reload_count"],
                    "prefix_eviction_count": st["prefix_eviction_count"],
                    "prefix_hit_count": st["prefix_hit_count"],
                    "hbm_dram_block_xfers": h2d + d2h,
                    "hbm_cxl_block_xfers": h2c + c2h,
                    "dram_cxl_block_xfers": d2c + c2d,
                    "total_transfer_time_ms": round(total_xfer_ms, 2),
                    "est_decode_round_ms": (
                        None if est_round_latency_ms is None else round(est_round_latency_ms, 2)
                    ),
                    "est_ms_per_output_token": (
                        None if est_ms_per_token is None else round(est_ms_per_token, 2)
                    ),
                    "est_tokens_per_sec": (
                        None if est_tokens_per_sec is None else round(est_tokens_per_sec, 2)
                    ),
                    "supported_context_len_b1": supported_ctx_b1,
                    "supported_concurrent_requests": admitted,
                }
            )

    _write_csv(out_dir / "exp_d_policy_comparison.csv", rows)
    _write_json(
        out_dir / "exp_d_policy_comparison.json",
        {
            "experiment": "Experiment D: Memory Tiering Policy Comparison (C++17 Replay)",
            "result_type": "Simulated Result (C++17 KVBlockManager Replay + Analytical Transfer Model)",
            "cpp_cli_binary": cli_path.name,
            "transfer_mode": "conservative host-staged serial (GPU <-> PCIe 24 GB/s <-> Host DRAM <-> CXL.mem 16 GB/s)",
            "disclaimer": DECODE_MODEL_DISCLAIMER,
            "rows": rows,
        },
    )
    return rows


# --- Roofline Dataset ---
def run_roofline_analysis(
    base_model: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: GPUComputeSpec,
    out_dir: Path,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant, kv_heads in (("MHA", 32), ("GQA", 8), ("MQA", 1)):
        for batch in BATCH_SIZES:
            cfg = replace(base_model, num_kv_heads=kv_heads, context_length=4096, batch_size=batch)
            cap = calculate_kv_capacity(cfg)
            flops = estimate_decode_flops(
                cfg, cap.model_weight_bytes, gpu_spec.weight_bytes_per_param
            )
            bytes_moved = (
                cap.model_weight_bytes + cap.total_kv_bytes + cap.kv_bytes_per_token_per_seq * batch
            )
            rp = evaluate_roofline(
                flops=flops,
                bytes_moved=bytes_moved,
                peak_tflops=gpu_spec.effective_peak_tflops,
                memory_bw_gbps=hierarchy.hbm.effective_bandwidth_gbps,
                phase="decode",
            )
            rows.append(
                {
                    "result_type": "Analytical Estimate",
                    "phase": "decode",
                    "attention_variant": variant,
                    "context_length": 4096,
                    "batch_size": batch,
                    "arithmetic_intensity": round(rp.arithmetic_intensity, 3),
                    "ridge_point": round(rp.ridge_point_flops_per_byte, 3),
                    "attainable_tflops": round(rp.attainable_tflops, 3),
                    "peak_tflops": rp.peak_tflops,
                    "hbm_bw_gbps": rp.memory_bw_gbps,
                    "bottleneck": rp.bottleneck,
                }
            )

    # Single reference prefill point (GQA, batch=1, ctx=2048) for Roofline contrast ONLY (NOT TTFT!)
    prefill_cfg = replace(base_model, context_length=2048, batch_size=1)
    pr = estimate_prefill_roofline_reference(prefill_cfg, hierarchy, gpu_spec)
    rows.append(
        {
            "result_type": "Analytical Estimate",
            "phase": "prefill_reference",
            "attention_variant": "GQA",
            "context_length": 2048,
            "batch_size": 1,
            "arithmetic_intensity": round(pr.arithmetic_intensity, 3),
            "ridge_point": round(pr.ridge_point_flops_per_byte, 3),
            "attainable_tflops": round(pr.attainable_tflops, 3),
            "peak_tflops": pr.peak_tflops,
            "hbm_bw_gbps": pr.memory_bw_gbps,
            "bottleneck": pr.bottleneck,
        }
    )

    _write_csv(out_dir / "roofline_points.csv", rows)
    _write_json(out_dir / "roofline_points.json", rows)
    return rows


def run_all_experiments(
    model_cfg_path: Path = DEFAULT_MODEL_CFG,
    tier_cfg_path: Path = DEFAULT_TIER_CFG,
    out_dir: Path = DEFAULT_OUT_DIR,
    model_key: str = "llama3_8b_gqa_24g",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model = load_model_config(model_cfg_path, model_key)
    hierarchy = load_tier_hierarchy(tier_cfg_path)
    gpu_spec = GPUComputeSpec()

    exp_a = run_experiment_a(base_model, hierarchy, gpu_spec, out_dir)
    exp_b = run_experiment_b(base_model, hierarchy, gpu_spec, out_dir)
    exp_c, breakeven = run_experiment_c(base_model, hierarchy, gpu_spec, out_dir)
    exp_d = run_experiment_d(base_model, hierarchy, gpu_spec, out_dir)
    roof = run_roofline_analysis(base_model, hierarchy, gpu_spec, out_dir)

    return {
        "exp_a_rows": len(exp_a),
        "exp_b_rows": len(exp_b),
        "exp_c_rows": len(exp_c),
        "exp_d_rows": len(exp_d),
        "roofline_rows": len(roof),
        "breakeven": breakeven,
        "exp_d_preview": exp_d,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CXL-Aware KV Cache Experiments A-D (Analytical & C++17 Replay)"
    )
    parser.add_argument("--model-config", type=Path, default=DEFAULT_MODEL_CFG)
    parser.add_argument("--tier-config", type=Path, default=DEFAULT_TIER_CFG)
    parser.add_argument("--model", type=str, default="llama3_8b_gqa_24g")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    summary = run_all_experiments(
        model_cfg_path=args.model_config,
        tier_cfg_path=args.tier_config,
        out_dir=args.out_dir,
        model_key=args.model,
    )
    print("================================================================================")
    print("Completed Experiments A-D + Roofline Analysis")
    print(f"  Output directory : {args.out_dir}")
    print(f"  Exp A rows       : {summary['exp_a_rows']} [Analytical Estimate]")
    print(f"  Exp B rows       : {summary['exp_b_rows']} [Analytical Estimate]")
    print(f"  Exp C rows       : {summary['exp_c_rows']} [Analytical Estimate]")
    print(f"  Exp D rows       : {summary['exp_d_rows']} [Simulated Result - C++17 Replay]")
    print(f"  Roofline points  : {summary['roofline_rows']} [Analytical Estimate]")
    print("--------------------------------------------------------------------------------")
    print("Experiment D Policy Comparison Summary (C++17 KVBlockManager Replay):")
    print(
        f"{'Scenario':20s} | {'Policy':20s} | {'Admit':7s} | {'KV(GiB)':7s} | "
        f"{'Xfer(GiB)':9s} | {'Offl':5s} | {'Reld':5s} | {'Round(ms)':9s}"
    )
    print("-" * 98)
    for r in summary["exp_d_preview"]:
        rnd = "N/A" if r["est_decode_round_ms"] is None else f"{r['est_decode_round_ms']:.1f}"
        print(
            f"{r['scenario_key']:20s} | {r['policy']:20s} | "
            f"{r['requests_admitted']:2d}/{r['requests_submitted']:2d}   | "
            f"{r['allocated_kv_gib']:7.2f} | {r['transferred_gib']:9.2f} | "
            f"{r['offload_count']:5d} | {r['reload_count']:5d} | {rnd:>9s}"
        )
    print("================================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
