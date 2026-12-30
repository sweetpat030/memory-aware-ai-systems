# Mini Compiler｜一個 operator 消失後，哪些 byte 真的消失？

## 1　研究問題與規格

假設一顆小型加速器要做兩層 MLP，第一層先算完 Z 再寫回，下一個 operator 讀 Z、做 ReLU、寫 H，最後一層讀 H。若 Z 沒有第二個消費者，把 ReLU 放進第一層的輸出階段，便能在暫存器內先截斷負值。這個選擇會改變流量和同時活著的張量。當片上空間剛好介於兩個需求量之間，差距尤其重要。若原先已做 in-place，或張量長期留在 CPU cache，效益會縮小。

固定 CPU FP32，seed 20261101，輸入 X 為 [B,32]，B 只驗證 1 和 8。權重 W₁ 為 [64,32]，W₂ 為 [16,64]，bias 各長 64、16。輸出 Y 為 [B,16]。定義 Z=XW₁ᵀ+b₁、H=max(0,Z)、Y=HW₂ᵀ+b₂。驗收先看 graph 的資料相依，再以 |結果−參考| ≤ 10⁻⁶ + 10⁻⁵|參考| 檢查每個元素。流量、容量與時間另外計算。

## 2　從 entry point 追到指令

```mermaid
flowchart TD
 A["run_project.py → make_model"] --> B["capture_fx.capture"]
 B --> C["mini_ir.from_fx"]
 C --> D["Baseline Linear / ReLU / Linear"]
 D --> E["fuse_linear_relu"]
 D --> F["graph_cost"]
 E --> F
 D --> G["generate_cpp"]
 E --> G
 G --> H["Clang → IR → shared library"]
 H --> I["Compare outputs"]
```

- `source/model.py` 建立 `nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))`。`source/capture_fx.py` 先 symbolic_trace，再 `ShapeProp(graph_module).propagate(torch.zeros(batch, 32, dtype=torch.float32))`。這個零張量是形狀範例。數值檢查另用多組輸入。
- `source/mini_ir.py` 的 `from_fx` 讀出 dependency 和 tensor_meta，建立 IRNode 與 MiniGraph。`activation_bytes` 把輸入與輸出元素總數乘四。限制在單輸入的序列型運算，遇到不支援的結構應拒絕。自訂 IR 便於檢查每一個欄位，代價是沒有通用編譯器的完整運算集與排程。
- `source/fusion_pass.py` 的 `fuse_linear_relu` 複製 graph，計算使用次數。關鍵原碼是 `uses[graph.output_name] += 1` 和 `relu.inputs == [linear.name] and uses[linear.name] == 1`。還要相鄰、型別符合、shape 相同。替換時用 `name=relu.name`，下游仍然讀原本的 H。若 Z 也是外部輸出，直接覆寫會改變觀測結果。新增的 `source/check_snapshot.py` 明確把 Z 標成輸出並確認不融合。
- `source/lower_cpp.py::generate_cpp` 產生靜態陣列和迴圈。打開 `generated/generated.cpp` 對照 `stage_baseline_b8_0` 與 `stage_fused_b8_0`。融合版本把比較放到寫回前，第二個 Linear 仍要讀 H。Clang 將 C++ 轉成 LLVM IR，再從 IR 編回可載入函式庫。這是 CPU 指令的編譯路徑。`source/rtl/mac_pe.v` 是獨立 signed INT16 乘法、32-bit 累加器，溢位可 wrap，沒有從這個圖自動產生電路。
- `source/tests/test_project.py::run_tests` 和 `run_project.py` 分別檢查結構、輸出、公式與再編譯路徑。`force_zero_relu` 把第一層權重清零、bias 設為 −1，理想輸出必等於第二層 bias。這種輸入能抓出把 ReLU 放錯位置的錯誤。

## 3　把 18.3% 與 16 KiB 分開手算

參數大小為 (32×64 + 64 + 64×16 + 16) × 4 = 12,608 B。B=8 時 X、Z、H、Y 分別為 1,024、2,048、2,048、512 B。每個 operator 各讀一次輸入、寫一次輸出。

|算子邊界|原圖 B|融合 B|
|---|---:|---:|
|X → Z 或 X → H|3,072|3,072|
|Z → H|4,096|0|
|H → Y|2,560|2,560|
|加上參數的累計|22,336|18,240|
|參數加最大同時存活量|16,704|15,680|

`source/cost_model.py::graph_cost` 以 `activation_bytes = sum(n.activation_bytes for n in graph.nodes)` 算整趟搬移，以 `live_bytes = max(n.activation_bytes for n in graph.nodes)` 算當下需要的空間。流量省 2 × 8 × 64 × 4 = 4,096 B，除以 22,336 得 18.34%。容量只省 1,024 B。16 KiB 等於 16,384 B，舊排程超出 320 B，新排程剩 704 B。每個 peak 都假設全部參數常駐且算子使用不同輸入輸出區。若 baseline 改成原地 ReLU，要重新計算這個結論。

乘加算兩次浮點運算，8 × 2 × (32×64 + 64×16) = 49,152 FLOP。8 PE × 每拍一次 MAC × 1 GHz × 2 = 16 GFLOP/s，故計算下界為 3.072 µs。記憶體 1 GB/s 時是 22.336 和 18.240 µs，128 GB/s 時只有 0.1745 和 0.1425 µs。取 max(compute,memory) 加 launch 開銷，在後一情況兩者同為 3.072 µs。這個理想下界沒有幫超容量 baseline 支付 spill 成本。

![實驗圖](../results/analysis.png)

圖的左側橫軸為 batch，縱軸為估算 bytes。右側比較模型時間，請對照 [成本 CSV](../results/cost_model.csv) 的 profile、bound 與 fits_full_residency。模型不含 cache line、DMA、bank conflict、同步或真實利用率。

## 4　實驗與反例

[原始紀錄](../results/verification_log.txt) 與 tests.json 一致，140 項 PASS，最大絕對誤差 2.38418579×10⁻⁷。這包含多種檢查，不能說有 140 個獨立模型。當次 Linux、PyTorch 2.15.0+cpu、Clang 18.1.3。本次 Windows 缺 torch，完整 FX 路徑 NOT RUN。執行 [README 的指令](../README.md)，先由封存 IR 重跑真正的 fusion pass 和兩組成本 profile。從 C++ 常數讀回權重，用 NumPy 重算零、全一、固定隨機輸入，每個 batch、每個變體各三個。原生 DLL 與 LLVM 重編 DLL 各 12 組通過，最大誤差均為 1.1921×10⁻⁷。兩組共用既有權重，因此無法發現原 FX 匯出權重就已錯的情況。

Windows 端使用 Clang 21 將 generated.cpp 輸出為 LLVM，先用 MSVC target 的物件連結 MinGW 遇到 __chkstk，重編時指定 GNU target 後可載入。仍有 target override 和 .drectve 警告。五項 MAC 檢查是另一批，Icarus 編譯驅動異常返回，已生成的 VVP 執行為 0。另以相同設定分開呼叫 ivlpp、ivl、vvp，完整乾淨重建三階段皆返回 0。詳見 [選錄](validation.txt)。

|CPU 中位數，µs|B1 原圖 → 融合|B8 原圖 → 融合|
|---|---|---|
|原始 [Linux](../results/cpu_benchmark_raw.csv)|1.17883 → 1.20158|10.726 → 9.56534|
|本次 [Windows A](../results/windows_run1.csv)|1.26426 → 1.59469|13.3739 → 10.5300|
|本次 [Windows B](../results/windows_run2.csv)|1.22008 → 1.57386|13.2332 → 10.3727|

`generated/benchmark_runtime.cpp` 使用 steady_clock，暖機 200 回，九次重複，B1 每次 12,000 回，B8 每次 3,000 回，輪換量測順序。Windows 兩次皆用 GCC 9.5 -O2。原始 B8 baseline 範圍 9.738–15.197，fused 9.035–12.130，有重疊。即使 byte 數下降，向量化、函式邊界、分支、頻率與 cache 命中也會改變 CPU 結果。B1 是直接反例。

## 5　下一個可否證的問題

若把 baseline 升級成 in-place ReLU，在 SRAM 介於 15,680 與 16,704 B 時，融合的容量優勢可能消失。先固定相同算子、權重、batch 和編譯旗標，逐個比較 out-of-place、in-place、fused 的 live set 和可行 schedule。再以固定 CPU 核心、隨機交錯執行、記錄 cache misses 和 cycles。若需要 NPU 結論，先補 tiling、spill 與 bank mapping 的 trace，用 cycle simulator 或 FPGA 計數器驗證。
