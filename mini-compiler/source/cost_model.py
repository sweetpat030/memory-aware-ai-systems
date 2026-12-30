"""Ideal tensor-boundary traffic and optimistic roofline time lower bounds.

Weights/biases read once per inference (ideal batch reuse). Each operator
reads its input and writes its output once. Excludes cache lines, spill,
tiling reloads, DMA, synchronization and real PE utilization.
"""
from dataclasses import dataclass, asdict
from math import prod

@dataclass(frozen=True)
class HardwareProfile:
    name: str
    peak_flops_s: float = 16e9
    bandwidth_bytes_s: float = 1e9
    sram_bytes: int = 16 * 1024
    launch_overhead_s: float = 0.0
    pe_count: int = 8
    clock_hz: float = 1e9
    mac_per_pe_cycle: int = 1

PROFILES = [HardwareProfile("A_low_BW", bandwidth_bytes_s=1e9),
            HardwareProfile("B_high_BW", bandwidth_bytes_s=128e9)]

def graph_cost(graph, params, profile):
    keys = {n.params_key for n in graph.nodes if n.params_key is not None}
    parameter_bytes = sum(params[k + suffix].nbytes for k in keys for suffix in [".weight", ".bias"])
    activation_bytes = sum(n.activation_bytes for n in graph.nodes)
    matmul_flops = sum(n.matmul_flops for n in graph.nodes)
    # Out-of-place operator-at-a-time schedule with all parameters resident.
    live_bytes = max(n.activation_bytes for n in graph.nodes)
    peak_resident_bytes = parameter_bytes + live_bytes
    total_bytes = parameter_bytes + activation_bytes
    compute_s = matmul_flops / profile.peak_flops_s
    memory_s = total_bytes / profile.bandwidth_bytes_s
    launch_s = len(graph.nodes) * profile.launch_overhead_s
    return {"batch": graph.input_shape[0], "profile": profile.name,
            "ops": len(graph.nodes), "matmul_flops": matmul_flops,
            "bias_adds": sum(n.bias_adds for n in graph.nodes),
            "relu_comparisons": sum(n.relu_comparisons for n in graph.nodes),
            "parameter_bytes": parameter_bytes, "activation_bytes": activation_bytes,
            "total_bytes": total_bytes, "arithmetic_intensity": matmul_flops / total_bytes,
            "compute_us": compute_s * 1e6, "memory_us": memory_s * 1e6,
            "launch_us": launch_s * 1e6,
            "estimated_lower_bound_us": (max(compute_s, memory_s) + launch_s) * 1e6,
            "bound": "memory" if memory_s > compute_s else "compute",
            "peak_resident_bytes": peak_resident_bytes,
            "fits_full_residency": peak_resident_bytes <= profile.sram_bytes,
            "sram_bytes": profile.sram_bytes,
            "prediction_kind": "hypothetical ideal lower bound, not hardware measurement"}
