# Can fusion change whether a graph fits in SRAM?

This fixed FP32 MLP isolates the cost of materializing the output of a linear layer before ReLU. For batch 8, fusion removes **4,096 of 22,336 modeled bytes** per invocation. An out-of-place schedule with resident parameters moves from 16,704 to 15,680 peak bytes, crossing a hypothetical 16 KiB capacity.

```mermaid
flowchart TD
 A["PyTorch MLP 32 → 64 → 16"] --> B["FX capture and shape propagation"]
 B --> C["MiniIR baseline"]
 C --> D["Single-use Linear + ReLU rewrite"]
 C --> E["Boundary bytes and residency"]
 D --> E
 C --> F["Static C++ kernels"]
 D --> F
 F --> G["Clang LLVM IR and execution"]
```

![Boundary traffic and lower bounds](results/analysis.png)

[Cost table](results/cost_model.csv) · [Detailed guide](docs/PROJECT_GUIDE_ZH.md) · [Verification output](docs/validation.txt)

The rewrite retains the activation's name and rejects a visible intermediate. The simple schedule exposes traffic explicitly. A tiled producer or an in-place epilogue would change the baseline. This is a compiler prototype with a teaching cost model. It has no NPU code generator, spill planner, tile search or measured DRAM counters.

## Evidence and reproduction

The archived suite records 140/140 checks. The snapshot review used serialized MiniIR and existing C++ because PyTorch was unavailable. It rechecked graph legality, cost, and twelve outputs per library against independent NumPy arithmetic, including one library rebuilt from LLVM IR. CPU batch-1 medians increased in both Windows runs while batch-8 medians decreased. See [run 1](results/windows_run1.csv) and [run 2](results/windows_run2.csv). Timing depends on code generation, cache behavior and the host.

From this directory in a disposable checkout, Python 3.11 with NumPy and GCC is enough for the snapshot path.

```sh
python -m pip install numpy==1.26.4
python source/check_snapshot.py
g++ -std=c++17 -O2 -ffp-contract=off -shared -fPIC generated/generated.cpp -o native.so
python source/check_snapshot.py native.so
g++ -std=c++17 -O2 generated/generated.cpp generated/benchmark_runtime.cpp -o bench
./bench
```

For a compiler-independent smoke test, stop after the second command. On MinGW use `native.dll` and omit `-fPIC`. To regenerate from FX on Linux with Clang, use the archived dependencies in `requirements.txt`, then `CXX=clang++ bash run_all.sh`. That command replaces generated artifacts and results. The optional signed INT16 MAC has a separate testbench.

## Ownership and next test

AI assistance included code, testing, debugging and documentation. My research responsibility is to explain fusion legality, define the memory boundary and test alternative schedules. My next test is an in-place baseline with measured cache misses.
