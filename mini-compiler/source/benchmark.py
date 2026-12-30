"""C++ steady-clock benchmark. CPU measurements are separate from accelerator estimates."""
import csv, json, subprocess
from pathlib import Path

def run_benchmark(root, compiler):
    root = Path(root); gen = root / "generated"; results = root / "results"
    declarations = "\n".join(f'extern "C" void {v}_b{b}(const float*, float*);'
                              for b in [1, 8] for v in ["baseline", "fused"])
    src = declarations + r'''
#include <chrono>
#include <iostream>
#include <algorithm>
#include <vector>
volatile float sink = 0;
using Fn = void(*)(const float*, float*);
double measure(Fn f, int batch, int iters) {
  std::vector<float> x(batch*32), y(batch*16);
  for (int i=0; i<batch*32; ++i) x[i] = ((i % 19)-9)*0.1f;
  for (int i=0; i<200; ++i) f(x.data(), y.data());
  auto t0 = std::chrono::steady_clock::now();
  for (int i=0; i<iters; ++i) f(x.data(), y.data());
  auto t1 = std::chrono::steady_clock::now();
  sink = y[0];
  return std::chrono::duration<double,std::micro>(t1-t0).count()/iters;
}
int main() {
  std::cout << "batch,variant,repeat,latency_us\n";
  for (int batch : {1,8}) {
    Fn base = batch == 1 ? baseline_b1 : baseline_b8;
    Fn fused = batch == 1 ? fused_b1 : fused_b8;
    int iters = batch == 1 ? 12000 : 3000;
    for (int rep=0; rep<9; ++rep) {
      for (int order=0; order<2; ++order) {
        bool use_fused = (rep + order)%2;
        double us=measure(use_fused ? fused : base, batch, iters);
        std::cout << batch << ',' << (use_fused ? "fused" : "baseline")
                  << ',' << rep << ',' << us << '\n';
      }
    }
  }
}
'''
    (gen / "benchmark_runtime.cpp").write_text(src)
    cmd = [compiler, "-std=c++17", "-O2", "-ffp-contract=off", str(gen / "generated.cpp"),
           str(gen / "benchmark_runtime.cpp"), "-o", str(gen / "benchmark_native")]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    out = subprocess.check_output([str(gen / "benchmark_native")], text=True)
    (results / "cpu_benchmark_raw.csv").write_text(out)
    import numpy as np
    rows = list(csv.DictReader(out.splitlines())); summary = []
    for batch in [1,8]:
        for variant in ["baseline", "fused"]:
            values = [float(r["latency_us"]) for r in rows if int(r["batch"])==batch and r["variant"]==variant]
            summary.append({"batch": batch, "variant":variant,"median_us":float(np.median(values)),
                            "min_us":min(values),"max_us":max(values),"repeats":len(values),
                            "iterations_per_repeat":12000 if batch==1 else 3000,
                            "warmup":200,"platform":"shared-host CPU; no GPU/NPU measurement"})
    (results / "cpu_benchmark_summary.json").write_text(json.dumps(summary,indent=2))
    return summary
