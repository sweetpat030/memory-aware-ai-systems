# Memory-aware AI systems

Three independent studies of data movement in AI workloads. They examine where to execute attention, where to keep shared KV blocks and when to eliminate an intermediate tensor.

**When does moving less data stop helping?** At 128 GB/s in the attention model, bank-local execution sends just 4,544 bytes across the shared link. Hybrid execution sends 1,065,344 bytes and still finishes sooner, in **9.013 µs versus 10.058 µs**. The bank-local path spends most of its time on local arithmetic. With a slower link, the answer changes.

![Modeled latency at 64, 128 and 256 GB/s. The lowest time shifts from bank-local to hybrid to central.](figures/attention-placement.svg)

[Sweep data](pim-attention/results/sweep.csv) · [Hardware assumptions](pim-attention/experiments/configs/lab8.json) · [Latency model](pim-attention/models/cost.py)

## Explore the three projects

|Study|What changes|Evidence and limits|
|---|---|---|
|[PIM-aware attention](pim-attention/README.md)|Banks return raw data, scores and values, or local softmax state.|73 tests and 99 numerical comparisons. The [modeled transitions](pim-attention/results/crossings.csv) occur near 114 and 251 GB/s for this configuration. The two-bank RTL checks dot products only. [Routed hold slack](pim-attention/results/rtl/summary.csv) is −0.129 ns.|
|[CXL-aware KV cache](kv-cache/README.md)|Two three-tier policies serve 24 requests and complete 48 decode steps.|A shared prefix reduces [logical migration](kv-cache/results/simulated/exp_d_policy_comparison.csv) from 113 to 53.5 GiB. Removing reuse leaves both at 113 GiB. The CPU benchmark measures host behavior separately.|
|[Hardware-aware mini compiler](mini-compiler/README.md)|A legal Linear–ReLU fusion removes one write and one read.|At batch 8, [estimated boundary traffic](mini-compiler/results/cost_model.csv) falls 18.34% and peak storage drops below 16 KiB. At batch 1, [CPU medians](mini-compiler/results/windows_run1.csv) increase after fusion.|

## Reproduce a result

From the repository root, use Python 3.11 to audit the saved comparisons. This reads the CSVs, checks matched work and recalculates the reported quantities. It requires no external packages.

```sh
python verify_results.py
```

To change the link bandwidth and rerun the analytical model, start a fresh environment and run the following commands from the root.

```sh
cd pim-attention
python -m pip install -r requirements.txt
python -m experiments.inspect_case --link 128
python -m pytest -q
```

Try 64 and 256 in place of 128. The fastest paths should be bank-local and central, respectively. The [validation notes](VALIDATION.md) distinguish the tests run on this distribution from archived measurements. Each project includes its own entry points, dependencies and results. Use separate environments for full regeneration.

## Research direction

The three studies use different units of work. Their results cannot be combined into a single speedup. A follow-up experiment would estimate bank imbalance from past decode steps, charge for migrating blocks, and compare the decision with static striping and a hindsight oracle on held-out traces. How long must an imbalance persist before remapping pays for itself?

## Scope and authorship

These are personal, AI-assisted research prototypes. AI tools contributed to design exploration, code, validation and documentation. I focus on workload definition, baseline selection, data movement accounting and the assumptions that could reverse a result. No GPU, physical CXL, DRAM-PIM or FPGA board performance is claimed. No open-source license has been granted.
