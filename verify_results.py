"""Audit the reported comparisons from the saved CSV files, using only Python."""
import csv
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    with (ROOT / path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def select(rows, **fields):
    matches = [row for row in rows if all(row[k] == v for k, v in fields.items())]
    check(len(matches) == 1, f"Expected one row matching {fields}, found {len(matches)}")
    return matches[0]


def attention():
    results = read("pim-attention/results/sweep.csv")
    check(len(results) == 486, "Unexpected sweep size")
    print("Attention | analytical latency per query in microseconds")
    for rate, expected in [("64", "pim"), ("128", "hybrid"), ("256", "central")]:
        times = {}
        for path, size in [("central", 2097168), ("hybrid", 1065344), ("pim", 4544)]:
            row = select(results, group="link", case=rate, requested=path)
            check(row["link"] == rate and row["path"] == path and row["fallback"] == "none",
                  "Unmatched path or rate")
            check((row["L"], row["d"], row["batch"], row["banks"], row["warm"])
                  == ("4096", "128", "1", "8", "False"), "Unexpected attention workload")
            check(int(row["link_bytes"]) == size, f"Link traffic changed for {path}")
            times[path] = float(row["ns"]) / 1000
        winner = min(times, key=times.get)
        check(winner == expected, "Placement changed")
        timing = ", ".join(f"{name} {time:.4f}" for name, time in times.items())
        print(f"  {rate} GB/s | {timing} | fastest {winner}")
    rtl = select(read("pim-attention/results/rtl/summary.csv"), stage="post_route_ooc")
    check(float(rtl["whs_ns"]) < 0, "Revisit the hold timing disclosure")
    print(f"  Archived route | hold FAIL ({rtl['whs_ns']} ns)")


def placement():
    results = read("kv-cache/results/simulated/exp_d_policy_comparison.csv")
    print("KV cache | cumulative logical migration in GiB")
    for scenario, expected in [("shared_prefix_rag", [113, 53.5]),
                               ("cxl_capacity_spill", [113, 113])]:
        traffic = []
        for policy in ["hbm_dram_cxl", "hbm_dram_cxl_prefix"]:
            row = select(results, scenario_key=scenario, policy=policy)
            check((row["requests_admitted"], row["decode_steps_executed"],
                   row["decode_steps_failed"]) == ("24", "48", "0"), "Unequal work")
            moves = int(row["offload_count"]) + int(row["reload_count"])
            size = moves * 16 * 2**20
            check(size == int(row["transferred_bytes"]), "Unreconciled KV transfer count")
            traffic.append(size / 2**30)
        check(traffic == expected, "Changed transfer comparison")
        print(f"  {scenario} | {traffic[0]:g} -> {traffic[1]:g}")


def fusion():
    results = read("mini-compiler/results/cost_model.csv")
    before, after = [select(results, batch="8", profile="A_low_BW", variant=v)
                     for v in ("baseline", "fused")]
    sizes = [int(r["total_bytes"]) for r in (before, after)]
    peaks = [int(r["peak_resident_bytes"]) for r in (before, after)]
    check(sizes == [22336, 18240] and sizes[0] - sizes[1] == 2 * 8 * 64 * 4,
          "Expected one saved write and one saved read")
    check(peaks == [16704, 15680] and peaks[1] <= 16 * 1024 < peaks[0], "Residency changed")
    print(f"Fusion | {sizes[0]} -> {sizes[1]} modeled bytes | {1 - sizes[1]/sizes[0]:.2%} saved")
    for run in (1, 2):
        rows = read(f"mini-compiler/results/windows_run{run}.csv")
        samples = [[float(r["latency_us"]) for r in rows
                    if r["batch"] == "1" and r["variant"] == variant]
                   for variant in ("baseline", "fused")]
        baseline, fused = map(statistics.median, samples)
        print(f"  CPU run {run} | batch 1 medians {baseline:.5f} -> {fused:.5f} us")


if __name__ == "__main__":
    attention()
    placement()
    fusion()
    print("Saved comparisons verified. No models, benchmarks or RTL were rerun by this script.")
