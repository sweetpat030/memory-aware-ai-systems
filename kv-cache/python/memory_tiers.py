"""Phase 3: CXL-Aware 3-Tier Logical Memory Hierarchy Model.

Models three logical tiers with conservative, configurable data paths:
  - Tier 0: GPU HBM (on-package high-bandwidth GPU memory)
  - Tier 1: Host DRAM (CPU-local DDR, GPU accesses via PCIe DMA pinned staging)
  - Tier 2: CXL Type 3 Memory (CPU-addressable byte-addressable CXL.mem expander)

Architectural Guardrails:
  1. Never assume a discrete GPU issues direct load/store accesses into CXL Type 3
     memory unless explicitly toggled (`requires_host_staging=False`) for a
     labeled hypothetical sensitivity study.
  2. SPDK is a user-space NVMe block-storage framework and is NOT required to
     access byte-addressable CXL Type 3 memory (CXL.mem).
  3. All default bandwidth and latency numbers are Literature / Assumed Modeling
     Parameters (NOT measured on real GPU or CXL hardware).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Optional

from python.kv_calculator import BYTES_PER_GIB, gib_to_bytes

SPDK_CLARIFICATION = (
    "CXL Type 3 (CXL.mem) is CPU-addressable, cache-coherent byte-addressable memory. "
    "SPDK (user-space NVMe block I/O) is NOT a required mechanism for accessing CXL Type 3 memory."
)

HOST_STAGING_NOTE = (
    "Conservative topology assumption: GPU <-> PCIe DMA <-> Host DRAM (pinned staging) "
    "<-> CPU Load/Store (CXL.mem) <-> CXL Type 3 Memory."
)


@dataclass
class MemoryTierSpec:
    """Specification and mutable occupancy state for a logical memory tier."""

    tier_id: int
    key: str
    name: str
    capacity_gib: float
    effective_bandwidth_gbps: float  # Decimal GB/s (1e9 bytes/s)
    access_latency_ns: float
    transfer_setup_latency_us: float
    transfer_path: str
    used_bytes: int = 0
    requires_host_staging: bool = False
    staging_copy_overhead_gbps: Optional[float] = None
    notes: str = ""
    parameter_source: str = "Literature / Assumed Parameter (NOT measured on real GPU/CXL)"

    def __post_init__(self) -> None:
        if self.capacity_gib < 0:
            raise ValueError(f"capacity_gib must be >= 0, got {self.capacity_gib}")
        if self.effective_bandwidth_gbps <= 0:
            raise ValueError(
                f"effective_bandwidth_gbps must be > 0, got {self.effective_bandwidth_gbps}"
            )
        if self.access_latency_ns < 0 or self.transfer_setup_latency_us < 0:
            raise ValueError("Latency values must be >= 0")

    @property
    def total_bytes(self) -> int:
        return gib_to_bytes(self.capacity_gib)

    @property
    def available_bytes(self) -> int:
        return max(0, self.total_bytes - self.used_bytes)

    @property
    def occupancy_ratio(self) -> float:
        if self.total_bytes == 0:
            return 0.0
        return self.used_bytes / self.total_bytes

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_bytes"] = self.total_bytes
        data["available_bytes"] = self.available_bytes
        data["occupancy_ratio"] = self.occupancy_ratio
        return data


@dataclass(frozen=True)
class TransferModelConfig:
    """Explicit assumptions governing inter-tier data movement timing."""

    requires_host_staging: bool = True
    include_extra_staging_memcpy: bool = False
    staging_overlap_ratio: float = 0.0  # 0.0 = strictly serial hops; 1.0 = fully pipelined hops
    compute_transfer_overlap_ratio: float = 0.0  # 0.0 = serial vs GPU decode; 1.0 = fully hidden
    shared_link_contention_factor: float = 1.0  # >1.0 penalizes BW under shared PCIe contention
    bandwidth_unit_note: str = "Decimal GB/s (10^9 bytes/s)"
    parameter_source: str = "Literature / Assumed Modeling Parameters"

    def __post_init__(self) -> None:
        if not (0.0 <= self.staging_overlap_ratio <= 1.0):
            raise ValueError("staging_overlap_ratio must be in [0, 1]")
        if not (0.0 <= self.compute_transfer_overlap_ratio <= 1.0):
            raise ValueError("compute_transfer_overlap_ratio must be in [0, 1]")
        if self.shared_link_contention_factor < 1.0:
            raise ValueError("shared_link_contention_factor must be >= 1.0")


@dataclass(frozen=True)
class TierHierarchy:
    """Complete 3-tier memory hierarchy (HBM -> Host DRAM -> CXL Type 3)."""

    hbm: MemoryTierSpec
    host_dram: MemoryTierSpec
    cxl: MemoryTierSpec
    topology_assumption: str = HOST_STAGING_NOTE
    spdk_note: str = SPDK_CLARIFICATION

    def with_overrides(
        self,
        *,
        hbm_capacity_gib: Optional[float] = None,
        hbm_bw_gbps: Optional[float] = None,
        dram_capacity_gib: Optional[float] = None,
        dram_bw_gbps: Optional[float] = None,
        dram_setup_us: Optional[float] = None,
        cxl_capacity_gib: Optional[float] = None,
        cxl_bw_gbps: Optional[float] = None,
        cxl_setup_us: Optional[float] = None,
        cxl_access_latency_ns: Optional[float] = None,
        cxl_requires_host_staging: Optional[bool] = None,
    ) -> "TierHierarchy":
        hbm = replace(
            self.hbm,
            capacity_gib=self.hbm.capacity_gib if hbm_capacity_gib is None else hbm_capacity_gib,
            effective_bandwidth_gbps=(
                self.hbm.effective_bandwidth_gbps if hbm_bw_gbps is None else hbm_bw_gbps
            ),
        )
        dram = replace(
            self.host_dram,
            capacity_gib=(
                self.host_dram.capacity_gib if dram_capacity_gib is None else dram_capacity_gib
            ),
            effective_bandwidth_gbps=(
                self.host_dram.effective_bandwidth_gbps if dram_bw_gbps is None else dram_bw_gbps
            ),
            transfer_setup_latency_us=(
                self.host_dram.transfer_setup_latency_us
                if dram_setup_us is None
                else dram_setup_us
            ),
        )
        cxl = replace(
            self.cxl,
            capacity_gib=self.cxl.capacity_gib if cxl_capacity_gib is None else cxl_capacity_gib,
            effective_bandwidth_gbps=(
                self.cxl.effective_bandwidth_gbps if cxl_bw_gbps is None else cxl_bw_gbps
            ),
            transfer_setup_latency_us=(
                self.cxl.transfer_setup_latency_us if cxl_setup_us is None else cxl_setup_us
            ),
            access_latency_ns=(
                self.cxl.access_latency_ns
                if cxl_access_latency_ns is None
                else cxl_access_latency_ns
            ),
            requires_host_staging=(
                self.cxl.requires_host_staging
                if cxl_requires_host_staging is None
                else cxl_requires_host_staging
            ),
        )
        return TierHierarchy(
            hbm=hbm,
            host_dram=dram,
            cxl=cxl,
            topology_assumption=self.topology_assumption,
            spdk_note=self.spdk_note,
        )

    def total_kv_capacity_gib(self, policy: str, hbm_kv_budget_gib: float) -> float:
        """Total usable KV capacity across tiers enabled by `policy`."""
        hbm_kv = max(0.0, hbm_kv_budget_gib)
        if policy == "hbm_only":
            return hbm_kv
        if policy == "hbm_dram":
            return hbm_kv + self.host_dram.capacity_gib
        if policy in ("hbm_dram_cxl", "hbm_dram_cxl_prefix"):
            return hbm_kv + self.host_dram.capacity_gib + self.cxl.capacity_gib
        raise ValueError(f"Unknown tiering policy: {policy!r}")

    def total_kv_capacity_bytes(self, policy: str, hbm_kv_budget_bytes: int) -> int:
        hbm_kv = max(0, hbm_kv_budget_bytes)
        if policy == "hbm_only":
            return hbm_kv
        if policy == "hbm_dram":
            return hbm_kv + self.host_dram.total_bytes
        if policy in ("hbm_dram_cxl", "hbm_dram_cxl_prefix"):
            return hbm_kv + self.host_dram.total_bytes + self.cxl.total_bytes
        raise ValueError(f"Unknown tiering policy: {policy!r}")


def _hop_time_ms(
    num_bytes: int,
    num_transfers: int,
    effective_bw_gbps: float,
    setup_latency_us: float,
    contention_factor: float,
) -> float:
    """Single-hop analytical transfer time in milliseconds.

    Formula:
        T_hop = (num_transfers * setup_latency) + (num_bytes / (effective_bw / contention))
    """
    if num_bytes <= 0 or num_transfers <= 0:
        return 0.0
    adj_bw_bytes_per_sec = (effective_bw_gbps * 1e9) / contention_factor
    setup_ms = (num_transfers * setup_latency_us) / 1_000.0
    payload_ms = (num_bytes / adj_bw_bytes_per_sec) * 1_000.0
    return setup_ms + payload_ms


def compute_transfer_time_ms(
    hierarchy: TierHierarchy,
    from_tier: str,
    to_tier: str,
    num_bytes: int,
    num_transfers: int = 1,
    transfer_cfg: Optional[TransferModelConfig] = None,
) -> float:
    """Compute migration time (ms) between any two logical tiers.

    For HBM <-> CXL:
      - When `requires_host_staging=True` (conservative default), traffic crosses:
          Hop 1: GPU HBM <-> PCIe DMA <-> Host DRAM pinned staging
          Hop 2: Host DRAM staging <-> CPU Load/Store (CXL.mem) <-> CXL Type 3 Memory
        With `staging_overlap_ratio` = alpha:
          T = setup_sum + max(p1, p2) + (1 - alpha) * min(p1, p2)
          (alpha = 0.0 -> strictly serial p1 + p2; alpha = 1.0 -> pipelined max(p1, p2))
      - When `requires_host_staging=False` (hypothetical direct CXL sensitivity only),
        only the CXL link hop is billed.
    """
    if num_bytes <= 0 or num_transfers <= 0 or from_tier == to_tier:
        return 0.0

    cfg = transfer_cfg or TransferModelConfig(
        requires_host_staging=hierarchy.cxl.requires_host_staging
    )
    pair = {from_tier.upper(), to_tier.upper()}

    if pair == {"HBM", "HOSTDRAM"} or pair == {"HBM", "DRAM"}:
        return _hop_time_ms(
            num_bytes=num_bytes,
            num_transfers=num_transfers,
            effective_bw_gbps=hierarchy.host_dram.effective_bandwidth_gbps,
            setup_latency_us=hierarchy.host_dram.transfer_setup_latency_us,
            contention_factor=cfg.shared_link_contention_factor,
        )

    if pair == {"HOSTDRAM", "CXL"} or pair == {"DRAM", "CXL"}:
        return _hop_time_ms(
            num_bytes=num_bytes,
            num_transfers=num_transfers,
            effective_bw_gbps=hierarchy.cxl.effective_bandwidth_gbps,
            setup_latency_us=hierarchy.cxl.transfer_setup_latency_us,
            contention_factor=1.0,  # CPU <-> CXL.mem link separate from GPU PCIe root link
        )

    if pair == {"HBM", "CXL"}:
        if not cfg.requires_host_staging:
            # Explicitly hypothetical direct GPU <-> CXL sensitivity path
            return _hop_time_ms(
                num_bytes=num_bytes,
                num_transfers=num_transfers,
                effective_bw_gbps=hierarchy.cxl.effective_bandwidth_gbps,
                setup_latency_us=hierarchy.cxl.transfer_setup_latency_us,
                contention_factor=cfg.shared_link_contention_factor,
            )

        # Conservative GPU <-> PCIe <-> Host DRAM staging <-> CXL.mem <-> CXL Type 3
        pcie_bw = (hierarchy.host_dram.effective_bandwidth_gbps * 1e9) / cfg.shared_link_contention_factor
        cxl_bw = hierarchy.cxl.effective_bandwidth_gbps * 1e9
        p_pcie_ms = (num_bytes / pcie_bw) * 1_000.0
        p_cxl_ms = (num_bytes / cxl_bw) * 1_000.0
        setup_ms = (
            num_transfers
            * (hierarchy.host_dram.transfer_setup_latency_us + hierarchy.cxl.transfer_setup_latency_us)
        ) / 1_000.0
        alpha = cfg.staging_overlap_ratio
        combined_payload_ms = max(p_pcie_ms, p_cxl_ms) + (1.0 - alpha) * min(p_pcie_ms, p_cxl_ms)

        extra_copy_ms = 0.0
        if cfg.include_extra_staging_memcpy and hierarchy.cxl.staging_copy_overhead_gbps:
            extra_copy_ms = (
                num_bytes / (hierarchy.cxl.staging_copy_overhead_gbps * 1e9)
            ) * 1_000.0
        return setup_ms + combined_payload_ms + extra_copy_ms

    raise ValueError(f"Unsupported tier pair: {from_tier!r} <-> {to_tier!r}")


def load_tier_hierarchy(config_path: str | Path) -> TierHierarchy:
    """Load Tier 0/1/2 specifications from configs/memory_tiers.json."""
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    tiers = raw["tiers"]
    meta = raw.get("metadata", {})
    param_src = meta.get(
        "parameter_type", "Literature / Assumed Parameters (NOT measured on real GPU/CXL)"
    )

    def _make_spec(key: str, data: dict) -> MemoryTierSpec:
        return MemoryTierSpec(
            tier_id=int(data["tier_id"]),
            key=key,
            name=data["name"],
            capacity_gib=float(data["capacity_gib"]),
            effective_bandwidth_gbps=float(data["effective_bandwidth_gbps"]),
            access_latency_ns=float(data["access_latency_ns"]),
            transfer_setup_latency_us=float(data["transfer_setup_latency_us"]),
            transfer_path=data["transfer_path"],
            requires_host_staging=bool(data.get("requires_host_staging", False)),
            staging_copy_overhead_gbps=(
                float(data["staging_copy_overhead_gbps"])
                if data.get("staging_copy_overhead_gbps") is not None
                else None
            ),
            notes=data.get("notes", ""),
            parameter_source=param_src,
        )

    return TierHierarchy(
        hbm=_make_spec("HBM", tiers["tier0_hbm"]),
        host_dram=_make_spec("HostDRAM", tiers["tier1_host_dram"]),
        cxl=_make_spec("CXL", tiers["tier2_cxl"]),
        topology_assumption=meta.get("topology_assumption", HOST_STAGING_NOTE),
        spdk_note=SPDK_CLARIFICATION,
    )


def default_tier_hierarchy() -> TierHierarchy:
    cfg = Path(__file__).resolve().parent.parent / "configs" / "memory_tiers.json"
    return load_tier_hierarchy(cfg)


def bytes_gib(num_bytes: int) -> float:
    return num_bytes / BYTES_PER_GIB
