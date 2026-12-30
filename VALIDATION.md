# Reproduction notes

The checks below ran in disposable copies of each project. The submitted result tables remain unchanged. Run each project's commands from its own directory. The three projects use separate Python module paths and may require different dependency versions.

|Project|Checks on the distribution|Separate or archived evidence|
|---|---|---|
|[Attention](pim-attention/README.md)|73 pytest tests. All 99 numerical checks, 486 sweep rows and five crossing rows matched the saved CSVs. Regenerated figures. Checked 66 RTL transactions and the isolated 20-cycle latency.|The sweep covers 162 paired scenarios, including repeated controls. The 8-bank latency estimate and 2-bank fixed-point RTL test have different scopes. Prior Vivado routing finished with 54 failing hold endpoints.|
|[KV cache](kv-cache/README.md)|Clean CMake and Ninja build, 2/2 CTest targets, 22 pytest tests, all 12 replay rows matched and six figures regenerated.|Host CPU measurements were collected separately. No real CXL traffic, model serving or end-to-end decoding time was measured.|
|[Compiler](mini-compiler/README.md)|Ran the fusion pass and both cost profiles from saved IR. Confirmed rejection of a visible intermediate. Rebuilt C++ and checked 12 outputs against NumPy. Five MAC checks passed.|The full 140-check FX suite is archived. PyTorch was unavailable for this pass. The LLVM round trip and two Windows timing runs are from an earlier independent review.|

The host used Windows x64, Python 3.11.9, NumPy 1.26.4, pytest 8.3.2, Matplotlib 3.9.2, GCC 9.5.0, CMake 4.0.1 and Ninja 1.11.1. The Icarus 12 development driver returned an error after emitting bytecode. Preprocessing, compilation and simulation were repeated with the individual tools. All three stages exited successfully for each of the two testbenches.

### Optional cross-check

From the attention directory, compare the most recent row with the KV project's causal attention implementation on four synthetic lengths. This check is optional. Each project's own test suite runs independently.

```sh
python -m experiments.check_existing ../kv-cache/python/attention_prototype.py
```

All four lengths (1, 17, 129 and 1,024) passed with absolute and relative tolerances of 2e-5. The largest observed absolute error was 1.79e-7. This checks the numerical operation, leaving the two performance models independent.

### Evidence

|Project|Selected run output|Technical notes in Traditional Chinese|
|---|---|---|
|Attention|[Validation](pim-attention/docs/validation.txt)|[Bank placement and stable softmax](pim-attention/docs/PROJECT_GUIDE_ZH.md)|
|KV cache|[Validation](kv-cache/docs/validation.txt)|[Block management and traffic accounting](kv-cache/docs/PROJECT_GUIDE_ZH.md)|
|Compiler|[Validation](mini-compiler/docs/validation.txt)|[Rewrite legality and SRAM residency](mini-compiler/docs/PROJECT_GUIDE_ZH.md)|

The saved logs include prior runs. Tests that regenerate outputs may replace tracked tables and figures. Use a fresh working copy to preserve the reference values.
