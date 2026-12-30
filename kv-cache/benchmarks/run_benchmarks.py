"""Cross-platform runner for Phase 6 real host CPU microbenchmarks.

Collects real host hardware/cache topology (Windows CIM on Windows; lscpu,
/proc/meminfo, numactl, and perf when available on Linux), runs the compiled
C++17 Release `cpu_memory_benchmark` binary, and writes strictly labeled
Measured Results to `results/measured/`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def _run_capture(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def collect_host_info() -> dict:
    info: dict = {
        "result_type": "Measured Host Environment Metadata",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }

    if platform.system() == "Windows":
        ps_script = (
            "$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 "
            "Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,L2CacheSize,L3CacheSize; "
            "$os = Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize,FreePhysicalMemory; "
            "$caches = Get-CimInstance Win32_CacheMemory | Select-Object Purpose,Level,InstalledSize; "
            "@{cpu=$cpu; memory_kb=$os; caches=$caches} | ConvertTo-Json -Depth 4"
        )
        raw = _run_capture(["powershell.exe", "-NoProfile", "-Command", ps_script])
        if raw:
            try:
                info["windows_hardware"] = json.loads(raw)
            except json.JSONDecodeError:
                info["windows_hardware_raw"] = raw
        info["linux_tools_status"] = (
            "Unavailable on native Windows (no WSL Linux distro installed): "
            "perf, lscpu, /proc/meminfo, numactl skipped cleanly."
        )
    else:
        for tool, cmd in (
            ("lscpu", ["lscpu"]),
            ("numactl", ["numactl", "--hardware"]),
            ("perf_version", ["perf", "--version"]),
        ):
            if shutil.which(cmd[0]):
                info[tool] = _run_capture(cmd)
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            info["proc_meminfo_head"] = meminfo.read_text(encoding="utf-8").splitlines()[:10]

    return info


def find_benchmark_binary(repo_root: Path) -> Path:
    candidates = [
        repo_root / "build" / "Release" / "cpu_memory_benchmark.exe",
        repo_root / "build" / "cpu_memory_benchmark.exe",
        repo_root / "build" / "cpu_memory_benchmark",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Compiled cpu_memory_benchmark binary not found. "
        "Build with CMake first (e.g., scripts/run_all.ps1 or cmake --build build --config Release)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real host CPU memory microbenchmarks")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test configuration")
    parser.add_argument("--warmups", type=int, default=3, help="Warmup iterations per benchmark")
    parser.add_argument("--repeats", type=int, default=11, help="Measured repetitions per benchmark")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "results" / "measured"
    out_dir.mkdir(parents=True, exist_ok=True)

    env_path = out_dir / "host_environment.json"
    host_info = collect_host_info()
    env_path.write_text(json.dumps(host_info, indent=2), encoding="utf-8")
    print(f"Saved host environment metadata -> {env_path}")

    binary = find_benchmark_binary(repo_root)
    csv_path = out_dir / "cpu_memory_benchmark.csv"
    json_path = out_dir / "cpu_memory_benchmark.json"

    cmd = [
        str(binary),
        "--warmups",
        str(args.warmups),
        "--repeats",
        str(args.repeats),
        "--csv",
        str(csv_path),
        "--json",
        str(json_path),
    ]
    if args.quick:
        cmd.append("--quick")

    print(f"Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=repo_root)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
