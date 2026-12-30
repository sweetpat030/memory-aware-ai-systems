# When should attention move to memory?

For one decode query, should banks return **K and V**, **scores and V**, or **softmax state**? A paired model compares all three under the same workload. A separate two-bank RTL experiment tests the dot-product and handshake mechanism.

```mermaid
flowchart TD
 A["Query + cached rows"] --> B["Capacity and placement check"]
 B --> C["Central · K and V"]
 B --> D["Hybrid · local scores and V"]
 B --> E["Bank-local · max, mass and vector"]
 C --> F["Central normalization and output"]
 D --> F
 E --> G["Rescale, merge and normalize"]
```

![Traffic by context length](results/figures/traffic.png)
![Modeled latency decomposition](results/figures/latency.png)

## What changes the winner?

[Cold KV, L = 4,096, d = 128, batch 1, eight banks](experiments/configs/lab8.json). Two-byte storage, FP32 arithmetic model and assumed multicast. Times in µs per query.

|Shared GB/s|Central|Hybrid|Bank-local|
|---:|---:|---:|---:|
|64|33.182|17.336|**10.094**|
|128|16.798|**9.013**|10.058|
|256|**8.606**|8.757|10.041|

Bank-local moves only 4,544 link bytes including requests, while still reading 2 MiB internally. The modeled transitions near 114 and 251 GB/s depend on arithmetic throughput, overlap and reduction costs. Moving an existing skewed layout can need 36 repeats to pay off. [Sweep](results/sweep.csv) · [Crossings](results/crossings.csv) · [Chinese walkthrough](docs/PROJECT_GUIDE_ZH.md)

The [mapping experiment](results/figures/mapping.png) isolates two layouts on the same bank-local engine. Moving the data pays off after 28 steps in that comparison. The stronger baseline can also choose hybrid execution on the original stripes, so the first win moves to step 36.

## Reproduce

Run from this directory in a fresh checkout. Run and boundary scripts regenerate CSV files. The case inspector leaves them untouched.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.inspect_case --link 128
python -m experiments.run
python -m experiments.boundaries
python -m experiments.figures
iverilog -g2012 -s tb -o dot.vvp rtl/dot.v rtl/rr_arbiter.v rtl/sync_fifo.v rtl/tb.sv
vvp -n dot.vvp
```

[Review](docs/validation.txt) reproduced 73 tests, 99 numerical comparisons, 162 paired scenarios including repeated controls, 486 rows and four checks against a separate KV implementation. The Windows Icarus driver required running its three components independently. The RTL passed 66 transactions and one isolated 20-cycle check. [Archived Artix-7 OOC routing](results/rtl/summary.csv) completed with **hold failure** (−0.129 ns). No new routing or board measurement.

The optional [route script](rtl/route.tcl) runs from the rtl directory with Vivado. The checked-in summary records the earlier run.

## Scope and contribution

I study which assumptions change the placement decision. AI assisted design, code, debugging, experiments and writing. The FIFO and arbiter come from my scheduler exercise. The stable reduction is an established method. The contribution here is an auditable comparison and a limited RTL check. There is no full softmax RTL, command-level DRAM model, physical PIM, measured energy, or compiler integration. Next, test mapping with delayed heat estimates and explicit bank queues.
