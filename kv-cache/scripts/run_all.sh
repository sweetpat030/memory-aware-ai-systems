#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== [1/5] Build & Test C++17 Targets (Release) ==="
cmake -S "$REPO_ROOT" -B "$REPO_ROOT/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$REPO_ROOT/build" --parallel
ctest --test-dir "$REPO_ROOT/build" --output-on-failure

echo ""
echo "=== [2/5] Run Python Unit & Integration Tests (pytest) ==="
"$PYTHON_BIN" -m pytest -v

echo ""
echo "=== [3/5] Phase 1 & Phase 2 Quick CLI Demos ==="
"$PYTHON_BIN" -m python.kv_calculator --model llama3_8b_gqa_24g --compare-attention
if [[ -x "$REPO_ROOT/build/kv_block_manager_cli" ]]; then
    echo ""
    "$REPO_ROOT/build/kv_block_manager_cli"
fi

echo ""
echo "=== [4/5] Phase 5 Experiments A-D Simulator & Figure Generation ==="
"$PYTHON_BIN" -m python.simulator
"$PYTHON_BIN" -m python.plot_results

echo ""
echo "=== [5/5] Phase 6 Real Host CPU Microbenchmark ==="
if [[ "${1:-}" == "--skip-bench" ]]; then
    echo "Skipped CPU microbenchmark (preserving existing results/measured/*)."
elif [[ "${1:-}" == "--full-bench" ]]; then
    "$PYTHON_BIN" "$REPO_ROOT/benchmarks/run_benchmarks.py" --warmups 3 --repeats 11
    "$PYTHON_BIN" -m python.plot_results
else
    "$PYTHON_BIN" "$REPO_ROOT/benchmarks/run_benchmarks.py" --quick
fi
