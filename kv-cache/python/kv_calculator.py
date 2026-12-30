"""Phase 1: Analytical LLM KV Cache Capacity Calculator.

Computes exact KV cache memory requirements for Multi-Head Attention (MHA),
Grouped-Query Attention (GQA), and Multi-Query Attention (MQA) across data types
(FP32, FP16, BF16, INT8), separates KV cache from model weights and runtime
overhead, distinguishes binary GiB/MiB from decimal GB/MB, and models the gap
between theoretical token bytes and block-aligned runtime allocations.

All outputs are explicitly labeled as Analytical Estimates (not measured runtime
GPU/CXL traces).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Sequence

BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024 ** 2
BYTES_PER_GIB = 1024 ** 3

BYTES_PER_KB = 1000
BYTES_PER_MB = 1000 ** 2
BYTES_PER_GB = 1000 ** 3

DTYPE_BYTES: dict[str, int] = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "int8": 1,
}

INT8_METADATA_CAVEAT = (
    "INT8 theoretical capacity assumes 1 byte/element and excludes quantization "
    "metadata (e.g., per-channel, per-head, or per-token/per-block FP16/FP32 "
    "scale factors and optional zero points), which adds a small real-world overhead."
)

RUNTIME_ALLOCATION_CAVEAT = (
    "Theoretical KV cache bytes assume exact token storage. Actual runtime "
    "allocation differs due to paged block rounding (internal fragmentation), "
    "pre-allocated KV pools, allocator alignment, and dynamic activation buffers."
)


def bytes_to_mib(num_bytes: int) -> float:
    """Convert exact byte count to binary mebibytes (MiB = 1024^2 B)."""
    return num_bytes / BYTES_PER_MIB


def bytes_to_mb(num_bytes: int) -> float:
    """Convert exact byte count to decimal megabytes (MB = 1000^2 B)."""
    return num_bytes / BYTES_PER_MB


def bytes_to_gib(num_bytes: int) -> float:
    """Convert exact byte count to binary gibibytes (GiB = 1024^3 B)."""
    return num_bytes / BYTES_PER_GIB


def bytes_to_gb(num_bytes: int) -> float:
    """Convert exact byte count to decimal gigabytes (GB = 1000^3 B)."""
    return num_bytes / BYTES_PER_GB


def gib_to_bytes(gib: float) -> int:
    """Convert GiB (binary) to nearest integer bytes."""
    return int(round(gib * BYTES_PER_GIB))


def compute_kv_cache_bytes(
    num_layers: int,
    batch_size: int,
    context_length: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
) -> int:
    """Exact theoretical KV cache size in bytes.

    Formula:
        KV Cache Bytes = 2 * Layers * Batch * Context Length * KV Heads * Head Dim * Bytes/Element

    The leading factor of 2 accounts for storing both Key (K) and Value (V) tensors.
    Note that only `num_kv_heads` (NOT `num_attention_heads`) appears in this formula.
    """
    values = {
        "num_layers": num_layers,
        "batch_size": batch_size,
        "context_length": context_length,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "bytes_per_element": bytes_per_element,
    }
    for field_name, val in values.items():
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ValueError(f"{field_name} must be a positive integer, got {val!r}")

    return (
        2
        * num_layers
        * batch_size
        * context_length
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )


@dataclass(frozen=True)
class ModelKVConfig:
    """Configuration for analytical LLM KV cache and HBM capacity modeling."""

    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    context_length: int
    batch_size: int = 1
    dtype: str = "fp16"
    available_hbm_gib: float = 24.0
    model_weight_size_gib: float = 15.0
    runtime_overhead_gib: float = 2.0
    block_size_tokens: Optional[int] = None
    name: str = "custom"

    def __post_init__(self) -> None:
        int_fields = (
            ("num_layers", self.num_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("context_length", self.context_length),
            ("batch_size", self.batch_size),
        )
        for field_name, value in int_fields:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")

        if self.num_kv_heads > self.num_attention_heads:
            raise ValueError(
                f"num_kv_heads ({self.num_kv_heads}) cannot exceed "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads}) for valid GQA/MHA/MQA grouping"
            )

        normalized_dtype = self.dtype.lower()
        if normalized_dtype not in DTYPE_BYTES:
            supported = ", ".join(sorted(DTYPE_BYTES))
            raise ValueError(f"Unsupported dtype {self.dtype!r}; supported: {supported}")
        object.__setattr__(self, "dtype", normalized_dtype)

        if self.available_hbm_gib <= 0:
            raise ValueError(f"available_hbm_gib must be > 0, got {self.available_hbm_gib}")
        if self.model_weight_size_gib < 0:
            raise ValueError(
                f"model_weight_size_gib must be >= 0, got {self.model_weight_size_gib}"
            )
        if self.runtime_overhead_gib < 0:
            raise ValueError(
                f"runtime_overhead_gib must be >= 0, got {self.runtime_overhead_gib}"
            )
        if self.block_size_tokens is not None:
            if (
                not isinstance(self.block_size_tokens, int)
                or isinstance(self.block_size_tokens, bool)
                or self.block_size_tokens < 1
            ):
                raise ValueError(
                    f"block_size_tokens must be a positive integer or None, got {self.block_size_tokens!r}"
                )

    @property
    def bytes_per_element(self) -> int:
        return DTYPE_BYTES[self.dtype]

    @property
    def attention_type(self) -> str:
        if self.num_attention_heads == 1 and self.num_kv_heads == 1:
            return "Single-Head"
        if self.num_kv_heads == self.num_attention_heads:
            return "MHA"
        if self.num_kv_heads == 1:
            return "MQA"
        return "GQA"

    @property
    def gqa_group_size(self) -> int:
        """Number of query attention heads sharing each KV head."""
        return self.num_attention_heads // self.num_kv_heads

    @property
    def kv_reduction_vs_mha(self) -> float:
        """KV cache size reduction factor compared to full MHA with same attention heads."""
        return self.num_attention_heads / self.num_kv_heads


@dataclass(frozen=True)
class KVCapacityReport:
    """Analytical capacity breakdown separating weights, overhead, and KV cache."""

    result_type: str
    model_name: str
    attention_type: str
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    gqa_group_size: int
    kv_reduction_vs_mha: float
    dtype: str
    bytes_per_element: int
    context_length: int
    batch_size: int

    # Exact byte metrics
    kv_bytes_per_token_per_seq: int
    kv_bytes_per_request: int
    total_kv_bytes: int
    block_size_tokens: Optional[int]
    blocks_per_request: Optional[int]
    allocated_kv_bytes_per_request: int
    total_allocated_kv_bytes: int
    internal_fragmentation_bytes: int
    internal_fragmentation_ratio: float

    # HBM budget breakdown (exact bytes)
    available_hbm_bytes: int
    model_weight_bytes: int
    runtime_overhead_bytes: int
    kv_budget_bytes: int
    total_required_hbm_bytes: int
    total_required_hbm_allocated_bytes: int

    # Binary (GiB/MiB) vs Decimal (GB/MB) conversions
    kv_per_request_mib: float
    kv_per_request_mb: float
    kv_per_request_gib: float
    kv_per_request_gb: float
    total_kv_mib: float
    total_kv_mb: float
    total_kv_gib: float
    total_kv_gb: float
    total_allocated_kv_gib: float
    total_allocated_kv_gb: float
    available_hbm_gib: float
    available_hbm_gb: float
    model_weight_gib: float
    runtime_overhead_gib: float
    kv_budget_gib: float
    kv_budget_gb: float
    total_required_hbm_gib: float
    total_required_hbm_allocated_gib: float

    # Capacity limits & feasibility
    fits_in_hbm: bool
    fits_in_hbm_allocated: bool
    hbm_occupancy_ratio: float
    hbm_occupancy_ratio_allocated: float
    kv_budget_occupancy_ratio: Optional[float]
    max_concurrent_requests: int
    max_concurrent_requests_allocated: int
    max_supported_context_length: int

    # Scientific transparency / caveats
    quantization_metadata_note: Optional[str]
    runtime_allocation_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def calculate_kv_capacity(config: ModelKVConfig) -> KVCapacityReport:
    """Compute theoretical and block-allocated KV cache footprints and HBM limits."""
    bpe = config.bytes_per_element

    kv_bytes_per_token = compute_kv_cache_bytes(
        num_layers=config.num_layers,
        batch_size=1,
        context_length=1,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        bytes_per_element=bpe,
    )
    kv_bytes_per_req = kv_bytes_per_token * config.context_length
    total_kv_bytes = kv_bytes_per_req * config.batch_size

    if config.block_size_tokens is not None:
        blocks_per_req = math.ceil(config.context_length / config.block_size_tokens)
        allocated_tokens_per_req = blocks_per_req * config.block_size_tokens
        allocated_kv_bytes_per_req = kv_bytes_per_token * allocated_tokens_per_req
        total_allocated_kv_bytes = allocated_kv_bytes_per_req * config.batch_size
    else:
        blocks_per_req = None
        allocated_kv_bytes_per_req = kv_bytes_per_req
        total_allocated_kv_bytes = total_kv_bytes

    frag_bytes = total_allocated_kv_bytes - total_kv_bytes
    frag_ratio = frag_bytes / total_allocated_kv_bytes if total_allocated_kv_bytes > 0 else 0.0

    available_hbm_bytes = gib_to_bytes(config.available_hbm_gib)
    model_weight_bytes = gib_to_bytes(config.model_weight_size_gib)
    runtime_overhead_bytes = gib_to_bytes(config.runtime_overhead_gib)
    kv_budget_bytes = available_hbm_bytes - model_weight_bytes - runtime_overhead_bytes

    total_required_hbm_bytes = model_weight_bytes + runtime_overhead_bytes + total_kv_bytes
    total_required_hbm_allocated_bytes = (
        model_weight_bytes + runtime_overhead_bytes + total_allocated_kv_bytes
    )

    fits_in_hbm = total_required_hbm_bytes <= available_hbm_bytes
    fits_in_hbm_allocated = total_required_hbm_allocated_bytes <= available_hbm_bytes
    hbm_occupancy_ratio = total_required_hbm_bytes / available_hbm_bytes
    hbm_occupancy_ratio_allocated = total_required_hbm_allocated_bytes / available_hbm_bytes

    if kv_budget_bytes > 0:
        kv_budget_occupancy_ratio: Optional[float] = total_kv_bytes / kv_budget_bytes
        max_concurrent_requests = kv_budget_bytes // kv_bytes_per_req
        max_concurrent_requests_allocated = kv_budget_bytes // allocated_kv_bytes_per_req
        max_supported_context_length = kv_budget_bytes // (
            config.batch_size * kv_bytes_per_token
        )
    else:
        kv_budget_occupancy_ratio = None
        max_concurrent_requests = 0
        max_concurrent_requests_allocated = 0
        max_supported_context_length = 0

    quant_note = INT8_METADATA_CAVEAT if config.dtype == "int8" else None

    return KVCapacityReport(
        result_type="Analytical Estimate",
        model_name=config.name,
        attention_type=config.attention_type,
        num_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        gqa_group_size=config.gqa_group_size,
        kv_reduction_vs_mha=config.kv_reduction_vs_mha,
        dtype=config.dtype,
        bytes_per_element=bpe,
        context_length=config.context_length,
        batch_size=config.batch_size,
        kv_bytes_per_token_per_seq=kv_bytes_per_token,
        kv_bytes_per_request=kv_bytes_per_req,
        total_kv_bytes=total_kv_bytes,
        block_size_tokens=config.block_size_tokens,
        blocks_per_request=blocks_per_req,
        allocated_kv_bytes_per_request=allocated_kv_bytes_per_req,
        total_allocated_kv_bytes=total_allocated_kv_bytes,
        internal_fragmentation_bytes=frag_bytes,
        internal_fragmentation_ratio=frag_ratio,
        available_hbm_bytes=available_hbm_bytes,
        model_weight_bytes=model_weight_bytes,
        runtime_overhead_bytes=runtime_overhead_bytes,
        kv_budget_bytes=kv_budget_bytes,
        total_required_hbm_bytes=total_required_hbm_bytes,
        total_required_hbm_allocated_bytes=total_required_hbm_allocated_bytes,
        kv_per_request_mib=bytes_to_mib(kv_bytes_per_req),
        kv_per_request_mb=bytes_to_mb(kv_bytes_per_req),
        kv_per_request_gib=bytes_to_gib(kv_bytes_per_req),
        kv_per_request_gb=bytes_to_gb(kv_bytes_per_req),
        total_kv_mib=bytes_to_mib(total_kv_bytes),
        total_kv_mb=bytes_to_mb(total_kv_bytes),
        total_kv_gib=bytes_to_gib(total_kv_bytes),
        total_kv_gb=bytes_to_gb(total_kv_bytes),
        total_allocated_kv_gib=bytes_to_gib(total_allocated_kv_bytes),
        total_allocated_kv_gb=bytes_to_gb(total_allocated_kv_bytes),
        available_hbm_gib=bytes_to_gib(available_hbm_bytes),
        available_hbm_gb=bytes_to_gb(available_hbm_bytes),
        model_weight_gib=bytes_to_gib(model_weight_bytes),
        runtime_overhead_gib=bytes_to_gib(runtime_overhead_bytes),
        kv_budget_gib=bytes_to_gib(kv_budget_bytes),
        kv_budget_gb=bytes_to_gb(kv_budget_bytes),
        total_required_hbm_gib=bytes_to_gib(total_required_hbm_bytes),
        total_required_hbm_allocated_gib=bytes_to_gib(total_required_hbm_allocated_bytes),
        fits_in_hbm=fits_in_hbm,
        fits_in_hbm_allocated=fits_in_hbm_allocated,
        hbm_occupancy_ratio=hbm_occupancy_ratio,
        hbm_occupancy_ratio_allocated=hbm_occupancy_ratio_allocated,
        kv_budget_occupancy_ratio=kv_budget_occupancy_ratio,
        max_concurrent_requests=max_concurrent_requests,
        max_concurrent_requests_allocated=max_concurrent_requests_allocated,
        max_supported_context_length=max_supported_context_length,
        quantization_metadata_note=quant_note,
        runtime_allocation_note=RUNTIME_ALLOCATION_CAVEAT,
    )


def compare_attention_variants(
    base_config: ModelKVConfig, gqa_kv_heads: int = 8
) -> dict[str, KVCapacityReport]:
    """Compare MHA, GQA, and MQA on identical layer/head_dim/context/batch settings."""
    if base_config.num_attention_heads < 2:
        raise ValueError("Comparing MHA/GQA/MQA requires num_attention_heads >= 2")
    if gqa_kv_heads < 2 or gqa_kv_heads >= base_config.num_attention_heads:
        raise ValueError(
            f"gqa_kv_heads ({gqa_kv_heads}) must satisfy 1 < gqa_kv_heads < num_attention_heads "
            f"({base_config.num_attention_heads})"
        )
    if base_config.num_attention_heads % gqa_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads ({base_config.num_attention_heads}) must be divisible by "
            f"gqa_kv_heads ({gqa_kv_heads})"
        )

    variants = {
        "MHA": replace(
            base_config,
            num_kv_heads=base_config.num_attention_heads,
            name=f"{base_config.name} [MHA]",
        ),
        "GQA": replace(
            base_config,
            num_kv_heads=gqa_kv_heads,
            name=f"{base_config.name} [GQA-{gqa_kv_heads}KV]",
        ),
        "MQA": replace(
            base_config,
            num_kv_heads=1,
            name=f"{base_config.name} [MQA]",
        ),
    }
    return {label: calculate_kv_capacity(cfg) for label, cfg in variants.items()}


def compare_dtypes(
    base_config: ModelKVConfig,
    dtypes: Sequence[str] = ("fp32", "fp16", "bf16", "int8"),
) -> dict[str, KVCapacityReport]:
    """Compare theoretical KV cache footprints across numeric precisions."""
    return {
        dt.lower(): calculate_kv_capacity(
            replace(base_config, dtype=dt.lower(), name=f"{base_config.name} [{dt.upper()}]")
        )
        for dt in dtypes
    }


def sweep_context_and_batch(
    base_config: ModelKVConfig,
    context_lengths: Iterable[int],
    batch_sizes: Iterable[int],
) -> list[KVCapacityReport]:
    """Sweep context lengths and batch sizes to inspect KV growth and HBM limits."""
    reports: list[KVCapacityReport] = []
    for ctx in context_lengths:
        for batch in batch_sizes:
            cfg = replace(base_config, context_length=ctx, batch_size=batch)
            reports.append(calculate_kv_capacity(cfg))
    return reports


def load_model_config(
    config_path: str | Path,
    model_key: Optional[str] = None,
    *,
    context_length: Optional[int] = None,
    batch_size: Optional[int] = None,
    dtype: Optional[str] = None,
    available_hbm_gib: Optional[float] = None,
    block_size_tokens: Optional[int] = None,
) -> ModelKVConfig:
    """Load a named model preset from configs/model_config.json with optional overrides."""
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    key = model_key or raw.get("default_model")
    models = raw.get("models", {})
    if key not in models:
        available = ", ".join(sorted(models))
        raise KeyError(f"Unknown model key {key!r}. Available presets: {available}")

    entry = models[key]
    return ModelKVConfig(
        name=entry.get("name", key),
        num_layers=entry["num_layers"],
        num_attention_heads=entry["num_attention_heads"],
        num_kv_heads=entry["num_kv_heads"],
        head_dim=entry["head_dim"],
        context_length=(
            context_length if context_length is not None else entry["default_context_length"]
        ),
        batch_size=batch_size if batch_size is not None else entry["default_batch_size"],
        dtype=dtype if dtype is not None else entry["dtype"],
        available_hbm_gib=(
            available_hbm_gib
            if available_hbm_gib is not None
            else entry["available_hbm_gib"]
        ),
        model_weight_size_gib=entry["model_weight_size_gib"],
        runtime_overhead_gib=entry["runtime_overhead_gib"],
        block_size_tokens=(
            block_size_tokens
            if block_size_tokens is not None
            else entry.get("block_size_tokens")
        ),
    )


def format_report_text(report: KVCapacityReport) -> str:
    """Format a single KVCapacityReport as a human-readable summary."""
    lines = [
        f"[{report.result_type}] {report.model_name}",
        f"  Attention: {report.attention_type} "
        f"(Q heads={report.num_attention_heads}, KV heads={report.num_kv_heads}, "
        f"group={report.gqa_group_size}:1, {report.kv_reduction_vs_mha:.1f}x smaller than MHA)",
        f"  Shape: L={report.num_layers}, head_dim={report.head_dim}, "
        f"dtype={report.dtype.upper()} ({report.bytes_per_element} B/elem), "
        f"context={report.context_length}, batch={report.batch_size}",
        f"  KV/token/seq: {report.kv_bytes_per_token_per_seq:,} B "
        f"({report.kv_bytes_per_token_per_seq / BYTES_PER_KIB:.2f} KiB)",
        f"  KV/request  : {report.kv_per_request_gib:.4f} GiB "
        f"({report.kv_per_request_gb:.4f} GB | {report.kv_bytes_per_request:,} B)",
        f"  Total KV    : {report.total_kv_gib:.4f} GiB "
        f"({report.total_kv_gb:.4f} GB | {report.total_kv_bytes:,} B)",
    ]
    if report.block_size_tokens is not None:
        lines.append(
            f"  Paged Alloc : {report.total_allocated_kv_gib:.4f} GiB "
            f"(block={report.block_size_tokens} tok, {report.blocks_per_request} blk/req, "
            f"internal frag={report.internal_fragmentation_ratio * 100:.2f}%)"
        )
    lines.extend(
        [
            f"  HBM Budget  : {report.available_hbm_gib:.2f} GiB ({report.available_hbm_gb:.2f} GB) = "
            f"Weights {report.model_weight_gib:.2f} GiB + Overhead {report.runtime_overhead_gib:.2f} GiB "
            f"+ KV Budget {report.kv_budget_gib:.2f} GiB",
            f"  HBM Required: {report.total_required_hbm_gib:.4f} GiB "
            f"({report.hbm_occupancy_ratio * 100:.2f}% of HBM) -> "
            f"{'FITS' if report.fits_in_hbm else 'EXCEEDS HBM'}",
            f"  Capacity Lim: max_concurrent_requests={report.max_concurrent_requests} "
            f"(paged={report.max_concurrent_requests_allocated}), "
            f"max_context_at_batch_{report.batch_size}={report.max_supported_context_length:,} tokens",
        ]
    )
    if report.quantization_metadata_note:
        lines.append(f"  INT8 Caveat : {report.quantization_metadata_note}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    default_cfg = Path(__file__).resolve().parent.parent / "configs" / "model_config.json"
    parser = argparse.ArgumentParser(
        description="Phase 1 Analytical LLM KV Cache Capacity Calculator"
    )
    parser.add_argument(
        "--config", type=Path, default=default_cfg, help="Path to model_config.json"
    )
    parser.add_argument("--model", type=str, default=None, help="Preset key in model_config.json")
    parser.add_argument("--context", type=int, default=None, help="Override context length")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--dtype",
        type=str,
        choices=sorted(DTYPE_BYTES),
        default=None,
        help="Override KV cache dtype",
    )
    parser.add_argument("--hbm-gib", type=float, default=None, help="Override available HBM GiB")
    parser.add_argument(
        "--compare-attention",
        action="store_true",
        help="Compare MHA vs GQA vs MQA on the selected configuration",
    )
    parser.add_argument(
        "--compare-dtypes",
        action="store_true",
        help="Compare FP32, FP16, BF16, INT8 on the selected configuration",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run context length (512..131072) and batch size (1..32) analytical sweep",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_model_config(
        args.config,
        args.model,
        context_length=args.context,
        batch_size=args.batch,
        dtype=args.dtype,
        available_hbm_gib=args.hbm_gib,
    )

    if args.compare_attention:
        gqa_heads = cfg.num_kv_heads if 1 < cfg.num_kv_heads < cfg.num_attention_heads else min(8, cfg.num_attention_heads // 2)
        results = compare_attention_variants(cfg, gqa_kv_heads=gqa_heads)
        if args.json:
            print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        else:
            print("=== Attention Variant Comparison (Analytical Estimate) ===")
            for label, rep in results.items():
                print(
                    f"{label:4s} | KV_heads={rep.num_kv_heads:2d} | "
                    f"Total KV={rep.total_kv_gib:7.4f} GiB ({rep.total_kv_gb:7.4f} GB) | "
                    f"MaxReqs={rep.max_concurrent_requests:4d} | "
                    f"Fits={rep.fits_in_hbm} | vs MHA={rep.kv_reduction_vs_mha:.1f}x smaller"
                )
        return 0

    if args.compare_dtypes:
        results = compare_dtypes(cfg)
        if args.json:
            print(json.dumps({k: v.to_dict() for k, v in results.items()}, indent=2))
        else:
            print("=== Data Type Comparison (Analytical Estimate) ===")
            for dt, rep in results.items():
                note = " *" if rep.quantization_metadata_note else ""
                print(
                    f"{dt.upper():4s} ({rep.bytes_per_element} B) | "
                    f"Total KV={rep.total_kv_gib:7.4f} GiB ({rep.total_kv_gb:7.4f} GB) | "
                    f"MaxReqs={rep.max_concurrent_requests:4d} | Fits={rep.fits_in_hbm}{note}"
                )
            print(f"* {INT8_METADATA_CAVEAT}")
        return 0

    if args.sweep:
        contexts = (512, 2048, 8192, 32768, 131072)
        batches = (1, 2, 4, 8, 16, 32)
        reports = sweep_context_and_batch(cfg, contexts, batches)
        if args.json:
            print(json.dumps([r.to_dict() for r in reports], indent=2))
        else:
            print(f"=== Context x Batch Analytical Sweep: {cfg.name} ===")
            print(
                f"{'Context':>8s} | {'Batch':>5s} | {'Total KV (GiB)':>14s} | "
                f"{'Total KV (GB)':>13s} | {'HBM Occ %':>9s} | {'MaxReqs':>7s} | {'Fits':>5s}"
            )
            print("-" * 78)
            for rep in reports:
                print(
                    f"{rep.context_length:8d} | {rep.batch_size:5d} | "
                    f"{rep.total_kv_gib:14.4f} | {rep.total_kv_gb:13.4f} | "
                    f"{rep.hbm_occupancy_ratio * 100:8.2f}% | "
                    f"{rep.max_concurrent_requests:7d} | {str(rep.fits_in_hbm):>5s}"
                )
        return 0

    report = calculate_kv_capacity(cfg)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
