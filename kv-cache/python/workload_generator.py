"""Deterministic LLM Workload & C++17 KVBlockManager Trace Generator.

Generates reproducible multi-request serving scenarios formatted as plain-text
replay traces consumed directly by `build/Release/kv_block_manager_cli --replay`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random


@dataclass(frozen=True)
class WorkloadScenario:
    """Named serving scenario for Policy Comparison (Experiment D)."""

    key: str
    title: str
    description: str
    block_size_tokens: int
    bytes_per_block: int
    hbm_kv_blocks: int
    dram_blocks: int
    cxl_blocks: int
    num_requests: int
    shared_prefix_tokens: int
    unique_prompt_tokens_min: int
    unique_prompt_tokens_max: int
    decode_steps_per_req: int
    seed: int = 20261207


def default_policy_scenarios(bytes_per_token: int = 131_072) -> list[WorkloadScenario]:
    """Three contrasting scenarios exercising HBM, Host DRAM, CXL, and Prefix Reuse.

    Scaled with Llama-3-8B GQA FP16 token footprint (131,072 B = 128 KiB/token).
    Using `block_size_tokens = 128` -> `bytes_per_block = 16 MiB` keeps C++ replay
    crisp and fast while representing exact multi-GiB KV capacities cleanly:
      - 448 HBM KV blocks  = 7.0 GiB (24 GiB HBM - 15 GiB weights - 2 GiB overhead)
      - 512 DRAM blocks    = 8.0 GiB (constrained Host DRAM quota per GPU to test CXL spill!)
      - 2048 CXL blocks    = 32.0 GiB (CXL Type 3 tier allocation per GPU)
    """
    block_tokens = 128
    bytes_per_block = bytes_per_token * block_tokens  # 16 MiB per coarse block

    return [
        WorkloadScenario(
            key="dram_pressure",
            title="S1: Moderate Concurrency (DRAM Spill)",
            description=(
                "20 concurrent requests (~4032 prompt + 4 decode tokens -> 32 blocks = 0.5 GiB each, "
                "10.0 GiB total KV allocated) against 7.0 GiB HBM KV budget + 8.0 GiB DRAM quota. "
                "HBM-only admits 14 and rejects 6; HBM+DRAM absorbs all 20 without spilling to CXL."
            ),
            block_size_tokens=block_tokens,
            bytes_per_block=bytes_per_block,
            hbm_kv_blocks=448,   # 7.0 GiB
            dram_blocks=512,     # 8.0 GiB per-GPU DRAM KV quota
            cxl_blocks=2048,     # 32.0 GiB per-GPU CXL KV quota
            num_requests=20,
            shared_prefix_tokens=0,
            unique_prompt_tokens_min=4032,
            unique_prompt_tokens_max=4032,
            decode_steps_per_req=4,
            seed=101,
        ),
        WorkloadScenario(
            key="cxl_capacity_spill",
            title="S2: High Concurrency (CXL Spill)",
            description=(
                "24 concurrent requests (~8128 prompt + 2 decode tokens -> 64 blocks = 1.0 GiB each, "
                "24.0 GiB total KV allocated) against 7.0 GiB HBM + 8.0 GiB DRAM quota. "
                "HBM-only admits 7, HBM+DRAM admits 15; only HBM+DRAM+CXL admits all 24."
            ),
            block_size_tokens=block_tokens,
            bytes_per_block=bytes_per_block,
            hbm_kv_blocks=448,   # 7.0 GiB
            dram_blocks=512,     # 8.0 GiB
            cxl_blocks=2048,     # 32.0 GiB
            num_requests=24,
            shared_prefix_tokens=0,
            unique_prompt_tokens_min=8128,
            unique_prompt_tokens_max=8128,
            decode_steps_per_req=2,
            seed=202,
        ),
        WorkloadScenario(
            key="shared_prefix_rag",
            title="S3: Shared Prefix RAG / Agent (50% Shared)",
            description=(
                "24 concurrent requests (~8128 prompt + 2 decode tokens) sharing a 4096-token "
                "system/document prefix. Prefix Cache reuse cuts allocated KV from 24.0 GiB to "
                "12.5 GiB, keeping every request inside HBM+DRAM with zero CXL spill."
            ),
            block_size_tokens=block_tokens,
            bytes_per_block=bytes_per_block,
            hbm_kv_blocks=448,   # 7.0 GiB
            dram_blocks=512,     # 8.0 GiB
            cxl_blocks=2048,     # 32.0 GiB
            num_requests=24,
            shared_prefix_tokens=4096,
            unique_prompt_tokens_min=4032,
            unique_prompt_tokens_max=4032,
            decode_steps_per_req=2,
            seed=303,
        ),
    ]


def write_replay_trace(scenario: WorkloadScenario, output_path: str | Path) -> Path:
    """Emit a deterministic plain-text replay trace for `kv_block_manager_cli --replay`."""
    rng = random.Random(scenario.seed)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    num_prefix_blocks = scenario.shared_prefix_tokens // scenario.block_size_tokens
    prefix_hashes = [0xA000_0000 + i for i in range(num_prefix_blocks)]

    lines = [
        f"# Scenario: {scenario.key} - {scenario.title}",
        f"# {scenario.description}",
        (
            f"CONFIG {scenario.block_size_tokens} {scenario.bytes_per_block} "
            f"{scenario.hbm_kv_blocks} {scenario.dram_blocks} {scenario.cxl_blocks}"
        ),
    ]

    for ph in prefix_hashes:
        lines.append(f"PREFIX_INSERT {ph} {scenario.block_size_tokens} HBM")

    # Admit all concurrent requests in the wave.
    for sid in range(1, scenario.num_requests + 1):
        unique_tok = rng.randint(
            scenario.unique_prompt_tokens_min, scenario.unique_prompt_tokens_max
        )
        hash_str = " ".join(str(h) for h in prefix_hashes)
        if num_prefix_blocks > 0:
            lines.append(f"ADMIT_REQ {sid} {num_prefix_blocks} {hash_str} {unique_tok}")
        else:
            lines.append(f"ADMIT_REQ {sid} 0 {unique_tok}")

    # Round-robin full-attention decode steps across admitted sequences.
    for _step in range(scenario.decode_steps_per_req):
        for sid in range(1, scenario.num_requests + 1):
            lines.append(f"DECODE_STEP {sid} 1")

    # Note: Do NOT release before end so final summary snapshot preserves resident state
    # while peak_active_sequences & peak_*_used_blocks capture high-water marks.
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
