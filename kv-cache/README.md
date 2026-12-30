# Where should the KV cache live?

A C++17 block manager replays allocation and decode events across three memory tiers. A separate NumPy prototype checks causal attention. The research question is whether a shared prompt changes the capacity and transfer costs of admitting the **same** work.

## Result at fixed work

![Controlled replay](docs/shared.svg)

In [Experiment D](results/simulated/exp_d_policy_comparison.csv), S3 admits 24/24 requests and executes 48 successful sequence steps for both three-tier policies. A preloaded 4,096-token shared prefix cuts logical migration by **52.65%** and allocated space from 24 to 12.5 GiB. S2 removes reuse and both transfer 113 GiB. HBM alone admits seven requests in S3, so its zero migration is an unequal-work comparison.

## Data flow and decisions

```mermaid
flowchart TD
  A["Synthetic requests"] --> B["Trace replay in C++"]
  B --> C["Sequence tables and prefix references"]
  C --> D["HBM slots"]
  D <--> E["Host DRAM slots"]
  E <--> F["CXL slots via host staging"]
  B --> G["Migration counts"]
  G --> H["Python transfer model"]
```

Fixed 128-token blocks trade tail waste for noncontiguous allocation. Free lists, LRU eviction, reference counts and slot swaps handle pressure. Prefix pinning prevents eviction during use. The manager tracks placement metadata. It does not run model inference or issue DMA. The [implementation guide](docs/PROJECT_GUIDE_ZH.md) works through individual events and a counter caveat.

## Reproduce in a disposable checkout

Run from this directory. Simulation and benchmark commands write results. Build before pytest because an integration test invokes the CLI. Tested with Python 3.11.9, NumPy 1.26.4, GCC 9.5, CMake 4.0.1 and Ninja 1.11.1.

```sh
python -m pip install -r requirements.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
python -m pytest -q
python -m python.simulator
python -m python.plot_results
python benchmarks/run_benchmarks.py --quick
```

[Validation](docs/validation.txt) includes 13 manager cases, a toolchain smoke test and 22 pytest cases. All 12 policy rows matched the archive. [Quick CPU measurements](results/measured/windows_quick.csv) use fewer repetitions than the archived run. Neither dataset measures GPU or CXL hardware.

The optional CPU benchmark records host metadata locally. Review generated files before redistribution. The plotter regenerates the six experiment figures from the included result tables.

## Limits and ownership

The trace uses a known prefix and serialized service assumptions. A sequence must fit in HBM at decode. Future tests should vary prefix lifetime, migration concurrency and host contention on independent traces. I use this project to study workload selection, memory accounting and validation. AI tools assisted with implementation, tests, debugging and writing. I am responsible for explaining the policy and reproducing the evidence.
