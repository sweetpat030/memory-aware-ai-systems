"""Phase 4: Analytical Performance, Roofline & Simplified Decode Cost Model.

Sub-models implemented:
  1. Capacity Model       (reuses python/kv_calculator.py directly)
  2. Data Transfer Model  (T = Setup Latency + Data Size / Effective BW, w/ staging/overlap/contention)
  3. Roofline Model       (AI = FLOPs / Bytes Moved; Attainable = min(Peak, BW * AI))
  4. Decode Cost Model    (Weight Read + KV Read + KV Write + GPU Compute + Offload/Reload Transfer)

Scientific Honesty Guardrails:
  - Simplified `estimated_decode_step_ms` is NOT claimed to be real vLLM TPOT.
  - Real TTFT is NOT emitted because end-to-end Prefill and Queueing are not simulated.
  - When a configuration cannot fit under `hbm_only` (or exceeds total tier capacity),
    `feasible=False` and latency/throughput fields are `None` (NEVER fabricated!).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from python.kv_calculator import (
    BYTES_PER_GIB,
    ModelKVConfig,
    calculate_kv_capacity,
)
from python.memory_tiers import (
    TierHierarchy,
    TransferModelConfig,
    compute_transfer_time_ms,
)

DECODE_MODEL_DISCLAIMER = (
    "Simplified analytical decode-step estimate (NOT real vLLM TPOT; TTFT omitted because "
    "full prefill & queueing are not simulated). Excludes Attention/GEMM kernel launch latency, "
    "scheduler/continuous-batching overhead, queueing delay, dynamic activation workspace, "
    "and host OS/NUMA jitter."
)


@dataclass(frozen=True)
class GPUComputeSpec:
    """Conservative assumed effective GPU compute specification (Literature Parameter)."""

    name: str = "Assumed FP16 Tensor-Core Class Accelerator (Conservative Effective)"
    effective_peak_tflops: float = 150.0  # Effective FP16 TFLOP/s (below datasheet sparse peak)
    weight_bytes_per_param: int = 2       # 2 for FP16/BF16 weights, 1 for INT8 weights
    parameter_source: str = "Literature / Assumed Parameter (NOT measured locally)"

    def __post_init__(self) -> None:
        if self.effective_peak_tflops <= 0:
            raise ValueError("effective_peak_tflops must be > 0")
        if self.weight_bytes_per_param < 1:
            raise ValueError("weight_bytes_per_param must be >= 1")


@dataclass(frozen=True)
class RooflinePoint:
    """Single analytical Roofline evaluation."""

    result_type: str
    phase: str  # "decode" or "prefill_reference"
    flops: float
    bytes_moved: int
    arithmetic_intensity: float  # FLOPs / byte
    peak_tflops: float
    memory_bw_gbps: float
    ridge_point_flops_per_byte: float
    attainable_tflops: float
    bottleneck: str  # "Memory-Bound" or "Compute-Bound"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DecodeCostEstimate:
    """Detailed analytical cost breakdown for one autoregressive decode step (1 token/seq)."""

    result_type: str
    policy: str
    model_name: str
    attention_type: str
    context_length: int
    batch_size: int
    block_size_tokens: int
    feasible: bool
    infeasible_reason: Optional[str]
    streaming_required: bool  # True when single sequence or batch exceeds HBM KV budget

    # Memory footprint & tier placement (bytes)
    model_weight_bytes: int
    runtime_overhead_bytes: int
    hbm_kv_budget_bytes: int
    total_kv_bytes: int
    hbm_kv_resident_bytes: int
    dram_kv_resident_bytes: int
    cxl_kv_resident_bytes: int
    hbm_occupancy_ratio: float
    dram_occupancy_ratio: float
    cxl_occupancy_ratio: float

    # Decode step memory traffic & compute
    weight_read_bytes: int
    kv_read_bytes: int
    kv_write_bytes: int
    total_hbm_bytes: int
    total_flops: float
    roofline_ai_flops_per_byte: float
    roofline_ridge_point: float
    roofline_attainable_tflops: float
    roofline_bottleneck: str

    # Offload / Reload transfer traffic for this decode step
    dram_transfer_bytes: int
    cxl_transfer_bytes: int
    total_transfer_bytes: int
    dram_transfer_ops: int
    cxl_transfer_ops: int

    # Latency breakdown (ms) — None if infeasible!
    weight_read_time_ms: Optional[float]
    kv_read_time_ms: Optional[float]
    kv_write_time_ms: Optional[float]
    hbm_memory_time_ms: Optional[float]
    compute_time_ms: Optional[float]
    gpu_base_step_time_ms: Optional[float]
    dram_transfer_time_ms: Optional[float]
    cxl_transfer_time_ms: Optional[float]
    total_transfer_time_ms: Optional[float]
    estimated_decode_step_ms: Optional[float]
    offload_penalty_ratio: Optional[float]  # estimated_decode_step_ms / gpu_base_step_time_ms
    estimated_tokens_per_sec: Optional[float]  # batch_size / (step_ms / 1000)

    # Explicit disclosure fields
    transfer_assumptions: dict
    disclaimer: str

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_roofline(
    flops: float,
    bytes_moved: int,
    peak_tflops: float,
    memory_bw_gbps: float,
    phase: str = "decode",
) -> RooflinePoint:
    """Standard Roofline calculation.

    Arithmetic Intensity = FLOPs / Bytes Moved
    Attainable Perf      = min(Peak Compute, Memory BW * AI)
    Ridge Point          = Peak Compute / Memory BW
    """
    if flops < 0 or bytes_moved <= 0:
        raise ValueError("flops must be >= 0 and bytes_moved must be > 0")
    if peak_tflops <= 0 or memory_bw_gbps <= 0:
        raise ValueError("peak_tflops and memory_bw_gbps must be > 0")

    peak_flops_per_s = peak_tflops * 1e12
    bw_bytes_per_s = memory_bw_gbps * 1e9
    ai = flops / float(bytes_moved)
    ridge = peak_flops_per_s / bw_bytes_per_s
    attainable_flops_per_s = min(peak_flops_per_s, bw_bytes_per_s * ai)
    bottleneck = "Memory-Bound" if ai < ridge else "Compute-Bound"

    return RooflinePoint(
        result_type="Analytical Estimate",
        phase=phase,
        flops=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=ai,
        peak_tflops=peak_tflops,
        memory_bw_gbps=memory_bw_gbps,
        ridge_point_flops_per_byte=ridge,
        attainable_tflops=attainable_flops_per_s / 1e12,
        bottleneck=bottleneck,
    )


def estimate_decode_flops(
    config: ModelKVConfig,
    weight_bytes: int,
    weight_bytes_per_param: int = 2,
) -> float:
    """Approximate FLOPs for one decode step across `config.batch_size` sequences.

    1. Dense linear projections (QKV + O + FFN + LM head): ~2 * B * N_params FLOPs
       (each MAC = 2 FLOPs; N_params estimated from static weight footprint).
    2. Causal self-attention score (Q @ K^T) + context (P @ V):
       4 * L * B * S * H_q * D_h FLOPs (uses query heads H_q even under GQA!).
    """
    approx_params = float(weight_bytes) / float(weight_bytes_per_param)
    linear_flops = 2.0 * config.batch_size * approx_params
    attention_flops = (
        4.0
        * config.num_layers
        * config.batch_size
        * config.context_length
        * config.num_attention_heads
        * config.head_dim
    )
    return linear_flops + attention_flops


def estimate_prefill_roofline_reference(
    config: ModelKVConfig,
    hierarchy: TierHierarchy,
    gpu_spec: Optional[GPUComputeSpec] = None,
) -> RooflinePoint:
    """Reference Prefill Roofline point (contrast against memory-bound Decode).

    NOTE: Provided strictly for Roofline arithmetic-intensity comparison; NOT a TTFT estimate.
    """
    spec = gpu_spec or GPUComputeSpec()
    cap = calculate_kv_capacity(config)
    approx_params = float(cap.model_weight_bytes) / float(spec.weight_bytes_per_param)
    total_tokens = config.batch_size * config.context_length
    linear_flops = 2.0 * total_tokens * approx_params
    # Causal prefill attention computes ~half of S x S matrix per layer/head.
    attn_flops = (
        2.0
        * config.num_layers
        * config.batch_size
        * (config.context_length ** 2)
        * config.num_attention_heads
        * config.head_dim
    )
    # Weights read once + full KV written once (simplified lower-bound traffic).
    bytes_moved = cap.model_weight_bytes + cap.total_kv_bytes
    return evaluate_roofline(
        flops=linear_flops + attn_flops,
        bytes_moved=bytes_moved,
        peak_tflops=spec.effective_peak_tflops,
        memory_bw_gbps=hierarchy.hbm.effective_bandwidth_gbps,
        phase="prefill_reference",
    )


def combine_compute_and_transfer_ms(
    gpu_base_ms: float,
    transfer_ms: float,
    overlap_ratio: float,
) -> float:
    """Combine GPU base step time with inter-tier transfer time.

    - overlap_ratio = 0.0 (serial):     gpu_base_ms + transfer_ms
    - overlap_ratio = 1.0 (pipelined):  max(gpu_base_ms, transfer_ms)
    - intermediate alpha in (0, 1):     max(gpu_base_ms, alpha * transfer_ms) + (1 - alpha) * transfer_ms
    """
    overlapped_part = overlap_ratio * transfer_ms
    serial_part = (1.0 - overlap_ratio) * transfer_ms
    return max(gpu_base_ms, overlapped_part) + serial_part


def estimate_decode_step_cost(
    config: ModelKVConfig,
    hierarchy: TierHierarchy,
    policy: str = "hbm_dram_cxl",
    *,
    gpu_spec: Optional[GPUComputeSpec] = None,
    transfer_cfg: Optional[TransferModelConfig] = None,
    include_writeback_evict_traffic: bool = False,
    shared_prefix_fraction: float = 0.0,
) -> DecodeCostEstimate:
    """Analytical cost model for one full-attention decode step across `policy`.

    For standard Full Attention decode, every active sequence reads its full historical KV.
    Any KV bytes spilled beyond `hbm_kv_budget_bytes` into Host DRAM or CXL must be
    reloaded into HBM during each decode step (optionally plus writeback/eviction traffic
    when swapping whole sequences in/out of HBM, controlled by `include_writeback_evict_traffic`).
    """
    if not (0.0 <= shared_prefix_fraction < 1.0):
        raise ValueError("shared_prefix_fraction must be in [0, 1)")

    spec = gpu_spec or GPUComputeSpec()
    t_cfg = transfer_cfg or TransferModelConfig(
        requires_host_staging=hierarchy.cxl.requires_host_staging
    )
    cap = calculate_kv_capacity(config)
    block_tokens = config.block_size_tokens or 16
    bytes_per_block = cap.kv_bytes_per_token_per_seq * block_tokens

    # If policy enables shared prefix reuse (Policy D) with batch > 1, the shared prefix
    # is stored ONCE across the batch instead of replicated `batch_size` times.
    if policy == "hbm_dram_cxl_prefix" and shared_prefix_fraction > 0.0 and config.batch_size > 1:
        shared_tokens = int(round(config.context_length * shared_prefix_fraction))
        unique_tokens = max(0, config.context_length - shared_tokens)
        effective_stored_kv_bytes = cap.kv_bytes_per_token_per_seq * (
            shared_tokens + config.batch_size * unique_tokens
        )
    else:
        effective_stored_kv_bytes = cap.total_kv_bytes

    hbm_budget = cap.kv_budget_bytes
    weight_bytes = cap.model_weight_bytes
    overhead_bytes = cap.runtime_overhead_bytes
    hbm_bw_bytes_s = hierarchy.hbm.effective_bandwidth_gbps * 1e9

    # Base decode step HBM traffic & Roofline (always full attention over context S).
    kv_read_bytes = cap.total_kv_bytes
    kv_write_bytes = cap.kv_bytes_per_token_per_seq * config.batch_size
    total_hbm_bytes = weight_bytes + kv_read_bytes + kv_write_bytes
    total_flops = estimate_decode_flops(config, weight_bytes, spec.weight_bytes_per_param)
    roof = evaluate_roofline(
        flops=total_flops,
        bytes_moved=total_hbm_bytes,
        peak_tflops=spec.effective_peak_tflops,
        memory_bw_gbps=hierarchy.hbm.effective_bandwidth_gbps,
        phase="decode",
    )

    transfer_assumptions = {
        "requires_host_staging": t_cfg.requires_host_staging,
        "include_extra_staging_memcpy": t_cfg.include_extra_staging_memcpy,
        "staging_overlap_ratio": t_cfg.staging_overlap_ratio,
        "compute_transfer_overlap_ratio": t_cfg.compute_transfer_overlap_ratio,
        "shared_link_contention_factor": t_cfg.shared_link_contention_factor,
        "include_writeback_evict_traffic": include_writeback_evict_traffic,
        "hbm_bw_gbps": hierarchy.hbm.effective_bandwidth_gbps,
        "dram_pcie_bw_gbps": hierarchy.host_dram.effective_bandwidth_gbps,
        "dram_setup_us": hierarchy.host_dram.transfer_setup_latency_us,
        "cxl_bw_gbps": hierarchy.cxl.effective_bandwidth_gbps,
        "cxl_setup_us": hierarchy.cxl.transfer_setup_latency_us,
        "gpu_peak_tflops": spec.effective_peak_tflops,
        "parameter_source": "Literature / Assumed Modeling Parameters (NOT real hardware)",
    }

    # Check if model weights + overhead already exceed HBM.
    if hbm_budget <= 0:
        return DecodeCostEstimate(
            result_type="Analytical Estimate",
            policy=policy,
            model_name=config.name,
            attention_type=config.attention_type,
            context_length=config.context_length,
            batch_size=config.batch_size,
            block_size_tokens=block_tokens,
            feasible=False,
            infeasible_reason="Model weights + runtime overhead exceed available GPU HBM.",
            streaming_required=False,
            model_weight_bytes=weight_bytes,
            runtime_overhead_bytes=overhead_bytes,
            hbm_kv_budget_bytes=hbm_budget,
            total_kv_bytes=effective_stored_kv_bytes,
            hbm_kv_resident_bytes=0,
            dram_kv_resident_bytes=0,
            cxl_kv_resident_bytes=0,
            hbm_occupancy_ratio=(weight_bytes + overhead_bytes) / cap.available_hbm_bytes,
            dram_occupancy_ratio=0.0,
            cxl_occupancy_ratio=0.0,
            weight_read_bytes=weight_bytes,
            kv_read_bytes=kv_read_bytes,
            kv_write_bytes=kv_write_bytes,
            total_hbm_bytes=total_hbm_bytes,
            total_flops=total_flops,
            roofline_ai_flops_per_byte=roof.arithmetic_intensity,
            roofline_ridge_point=roof.ridge_point_flops_per_byte,
            roofline_attainable_tflops=roof.attainable_tflops,
            roofline_bottleneck=roof.bottleneck,
            dram_transfer_bytes=0,
            cxl_transfer_bytes=0,
            total_transfer_bytes=0,
            dram_transfer_ops=0,
            cxl_transfer_ops=0,
            weight_read_time_ms=None,
            kv_read_time_ms=None,
            kv_write_time_ms=None,
            hbm_memory_time_ms=None,
            compute_time_ms=None,
            gpu_base_step_time_ms=None,
            dram_transfer_time_ms=None,
            cxl_transfer_time_ms=None,
            total_transfer_time_ms=None,
            estimated_decode_step_ms=None,
            offload_penalty_ratio=None,
            estimated_tokens_per_sec=None,
            transfer_assumptions=transfer_assumptions,
            disclaimer=DECODE_MODEL_DISCLAIMER,
        )

    # Greedy hottest-tier placement: fill HBM KV budget -> Host DRAM -> CXL Type 3.
    total_allowed_kv = hierarchy.total_kv_capacity_bytes(policy, hbm_budget)
    if effective_stored_kv_bytes > total_allowed_kv:
        reason = (
            f"Required KV ({effective_stored_kv_bytes / BYTES_PER_GIB:.2f} GiB) exceeds "
            f"{policy} KV capacity ({total_allowed_kv / BYTES_PER_GIB:.2f} GiB). "
            "Marked infeasible (no latency fabricated)."
        )
        hbm_occ = (weight_bytes + overhead_bytes + effective_stored_kv_bytes) / cap.available_hbm_bytes
        return DecodeCostEstimate(
            result_type="Analytical Estimate",
            policy=policy,
            model_name=config.name,
            attention_type=config.attention_type,
            context_length=config.context_length,
            batch_size=config.batch_size,
            block_size_tokens=block_tokens,
            feasible=False,
            infeasible_reason=reason,
            streaming_required=True,
            model_weight_bytes=weight_bytes,
            runtime_overhead_bytes=overhead_bytes,
            hbm_kv_budget_bytes=hbm_budget,
            total_kv_bytes=effective_stored_kv_bytes,
            hbm_kv_resident_bytes=min(effective_stored_kv_bytes, hbm_budget),
            dram_kv_resident_bytes=(
                0
                if policy == "hbm_only"
                else min(
                    max(0, effective_stored_kv_bytes - hbm_budget),
                    hierarchy.host_dram.total_bytes,
                )
            ),
            cxl_kv_resident_bytes=(
                0
                if policy in ("hbm_only", "hbm_dram")
                else min(
                    max(0, effective_stored_kv_bytes - hbm_budget - hierarchy.host_dram.total_bytes),
                    hierarchy.cxl.total_bytes,
                )
            ),
            hbm_occupancy_ratio=hbm_occ,
            dram_occupancy_ratio=(
                0.0
                if policy == "hbm_only" or hierarchy.host_dram.total_bytes == 0
                else min(1.0, max(0, effective_stored_kv_bytes - hbm_budget) / hierarchy.host_dram.total_bytes)
            ),
            cxl_occupancy_ratio=(
                0.0
                if policy in ("hbm_only", "hbm_dram") or hierarchy.cxl.total_bytes == 0
                else min(
                    1.0,
                    max(0, effective_stored_kv_bytes - hbm_budget - hierarchy.host_dram.total_bytes)
                    / hierarchy.cxl.total_bytes,
                )
            ),
            weight_read_bytes=weight_bytes,
            kv_read_bytes=kv_read_bytes,
            kv_write_bytes=kv_write_bytes,
            total_hbm_bytes=total_hbm_bytes,
            total_flops=total_flops,
            roofline_ai_flops_per_byte=roof.arithmetic_intensity,
            roofline_ridge_point=roof.ridge_point_flops_per_byte,
            roofline_attainable_tflops=roof.attainable_tflops,
            roofline_bottleneck=roof.bottleneck,
            dram_transfer_bytes=0,
            cxl_transfer_bytes=0,
            total_transfer_bytes=0,
            dram_transfer_ops=0,
            cxl_transfer_ops=0,
            weight_read_time_ms=None,
            kv_read_time_ms=None,
            kv_write_time_ms=None,
            hbm_memory_time_ms=None,
            compute_time_ms=None,
            gpu_base_step_time_ms=None,
            dram_transfer_time_ms=None,
            cxl_transfer_time_ms=None,
            total_transfer_time_ms=None,
            estimated_decode_step_ms=None,
            offload_penalty_ratio=None,
            estimated_tokens_per_sec=None,
            transfer_assumptions=transfer_assumptions,
            disclaimer=DECODE_MODEL_DISCLAIMER,
        )

    hbm_res = min(effective_stored_kv_bytes, hbm_budget)
    spill_after_hbm = max(0, effective_stored_kv_bytes - hbm_res)
    dram_res = (
        0
        if policy == "hbm_only"
        else min(spill_after_hbm, hierarchy.host_dram.total_bytes)
    )
    cxl_res = (
        0
        if policy in ("hbm_only", "hbm_dram")
        else max(0, spill_after_hbm - dram_res)
    )

    streaming_required = spill_after_hbm > 0

    # Per decode step, spilled KV blocks must be read (reloaded) into HBM for full attention.
    # For read-only historical KV (already backed in DRAM/CXL), only reload is required unless
    # dirty/unbacked swap writeback is explicitly enabled (2x traffic).
    dir_multiplier = 2 if include_writeback_evict_traffic else 1
    dram_xfer_bytes = dram_res * dir_multiplier
    cxl_xfer_bytes = cxl_res * dir_multiplier
    # Coalesce per-request block DMA ops conservatively at block granularity.
    dram_ops = (dram_xfer_bytes + bytes_per_block - 1) // bytes_per_block if dram_xfer_bytes > 0 else 0
    cxl_ops = (cxl_xfer_bytes + bytes_per_block - 1) // bytes_per_block if cxl_xfer_bytes > 0 else 0

    weight_ms = (weight_bytes / hbm_bw_bytes_s) * 1_000.0
    kv_read_ms = (kv_read_bytes / hbm_bw_bytes_s) * 1_000.0
    kv_write_ms = (kv_write_bytes / hbm_bw_bytes_s) * 1_000.0
    hbm_mem_ms = weight_ms + kv_read_ms + kv_write_ms
    compute_ms = (total_flops / (spec.effective_peak_tflops * 1e12)) * 1_000.0
    gpu_base_ms = max(compute_ms, hbm_mem_ms)

    dram_xfer_ms = compute_transfer_time_ms(
        hierarchy, "HostDRAM", "HBM", dram_xfer_bytes, dram_ops, t_cfg
    )
    cxl_xfer_ms = compute_transfer_time_ms(
        hierarchy, "CXL", "HBM", cxl_xfer_bytes, cxl_ops, t_cfg
    )
    total_xfer_ms = dram_xfer_ms + cxl_xfer_ms

    step_ms = combine_compute_and_transfer_ms(
        gpu_base_ms, total_xfer_ms, t_cfg.compute_transfer_overlap_ratio
    )
    penalty = step_ms / gpu_base_ms if gpu_base_ms > 0 else 1.0
    tok_per_s = config.batch_size / (step_ms / 1_000.0) if step_ms > 0 else 0.0

    return DecodeCostEstimate(
        result_type="Analytical Estimate",
        policy=policy,
        model_name=config.name,
        attention_type=config.attention_type,
        context_length=config.context_length,
        batch_size=config.batch_size,
        block_size_tokens=block_tokens,
        feasible=True,
        infeasible_reason=None,
        streaming_required=streaming_required,
        model_weight_bytes=weight_bytes,
        runtime_overhead_bytes=overhead_bytes,
        hbm_kv_budget_bytes=hbm_budget,
        total_kv_bytes=effective_stored_kv_bytes,
        hbm_kv_resident_bytes=hbm_res,
        dram_kv_resident_bytes=dram_res,
        cxl_kv_resident_bytes=cxl_res,
        hbm_occupancy_ratio=(weight_bytes + overhead_bytes + hbm_res) / cap.available_hbm_bytes,
        dram_occupancy_ratio=(
            dram_res / hierarchy.host_dram.total_bytes if hierarchy.host_dram.total_bytes > 0 else 0.0
        ),
        cxl_occupancy_ratio=(
            cxl_res / hierarchy.cxl.total_bytes if hierarchy.cxl.total_bytes > 0 else 0.0
        ),
        weight_read_bytes=weight_bytes,
        kv_read_bytes=kv_read_bytes,
        kv_write_bytes=kv_write_bytes,
        total_hbm_bytes=total_hbm_bytes,
        total_flops=total_flops,
        roofline_ai_flops_per_byte=roof.arithmetic_intensity,
        roofline_ridge_point=roof.ridge_point_flops_per_byte,
        roofline_attainable_tflops=roof.attainable_tflops,
        roofline_bottleneck=roof.bottleneck,
        dram_transfer_bytes=dram_xfer_bytes,
        cxl_transfer_bytes=cxl_xfer_bytes,
        total_transfer_bytes=dram_xfer_bytes + cxl_xfer_bytes,
        dram_transfer_ops=dram_ops,
        cxl_transfer_ops=cxl_ops,
        weight_read_time_ms=weight_ms,
        kv_read_time_ms=kv_read_ms,
        kv_write_time_ms=kv_write_ms,
        hbm_memory_time_ms=hbm_mem_ms,
        compute_time_ms=compute_ms,
        gpu_base_step_time_ms=gpu_base_ms,
        dram_transfer_time_ms=dram_xfer_ms,
        cxl_transfer_time_ms=cxl_xfer_ms,
        total_transfer_time_ms=total_xfer_ms,
        estimated_decode_step_ms=step_ms,
        offload_penalty_ratio=penalty,
        estimated_tokens_per_sec=tok_per_s,
        transfer_assumptions=transfer_assumptions,
        disclaimer=DECODE_MODEL_DISCLAIMER,
    )
