extern "C" void baseline_b1(const float*, float*);
extern "C" void fused_b1(const float*, float*);
extern "C" void baseline_b8(const float*, float*);
extern "C" void fused_b8(const float*, float*);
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
