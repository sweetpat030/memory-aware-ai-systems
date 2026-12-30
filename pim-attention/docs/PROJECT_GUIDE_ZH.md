# PIM Attention｜只回傳摘要，為什麼還會輸？

## 1　工作負載決定問題

單頭、單一新 query 的 decode，每一步都要計算 q 和長度 L 的所有有效 K 的內積，再用 softmax 權重加總 V。中心端把整份歷史搬過來，鏈路負擔和 L 一起成長。如果讓 bank 先算一部分，只要局部計算、回傳和合併成本夠低，才能縮短時間。短 context、資料已在 SRAM、bank 運算很慢或嚴重偏載時，省流量這件事本身不夠。Prefill 可重用資料的方式也不同，不能把這份結論直接套用。

輸入 q 為 [d]，K、V 各 [L,d]，布林 keep 為 [L]，bank IDs 為 [L]，輸出為 [d]。`reference/attention.py::inputs` 檢查形狀與有限值。全遮罩約定回零。數值 oracle 是 FP64，候選是 FP32，模型內的 storage=2 僅用於位元組計算。RTL 是另一路 Q1.7 實驗，三者不能混稱 FP16 硬體。

## 2　資料和控制分別走哪裡

```mermaid
flowchart TD
 A["lab8.json + live rows"] --> B["planner.plan legal route"]
 A --> C["blocks.replay bank and slot"]
 B --> D["cost.estimate"]
 C --> D
 D --> E["Byte ledger"]
 D --> F["Slowest bank and overlap"]
 E --> G["Paired latency and winner"]
 F --> G
 H["Independent FP64 dense"] --> I["Compare FP32 candidates"]
```

從 `python -m experiments.inspect_case --link 128` 進入。`experiments/inspect_case.py::main` 將參數覆在 BASE 上，`models/cost.py::estimate` 依序呼叫 `mapping/planner.py::plan` 和 `memory/blocks.py::replay`。

1. **合法性**。每 bank 容量 64 MiB，scratch 32 KiB，中心 SRAM 256 KiB，每塊 16 列。雙緩衝下中心保留量為 128×2 + (128+2)×4 + 2×16×(2×128×2+4) = 17,288 B。K/V 分離或 bank scratch 不夠會 fallback。看 CSV 時先同時讀 requested、path、fallback。所有容量都不夠時直接丟出錯誤，沒有模擬外部溢出層。
2. **配置**。每塊 2×16×128×2 = 8,192 B。stripe 用 `bank=i%n`，contiguous 把相鄰範圍交給同一 bank。aware 依有效列數由大到小排序，在有空槽的 bank 中依負載、已用槽、編號選最小。這是知道當下活躍列的 greedy heuristic，沒有未來預測器。
3. **資料路徑**。Central 把 K、V 交給中心端。Hybrid 在 bank 算 score 並送出 FP32 logits 和 V，中心做完整正規化。PIM 連 weighted sum 一起放在 bank，只回傳每個非空 partition 的狀態。輸出寫回 SRAM 另計。Python 便於控制每一個代價，RTL 專門確認 queue、控制與有號乘加。
4. **延遲**。每個 stage 按位元組或運算量除吞吐量。`pipeline` 取耗時最大者，其餘 stage 若可重疊只計各自時間除以 waves。再加 dispatch、metadata、回傳、merge、搬移與最後輸出。這個等波次模型沒有 row-buffer conflict、refresh、command bus 排隊和真實 DRAM 時序。

## 3　親手合併一次 softmax

定義 sᵢ=q·kᵢ/√d。每一組保留 m=max s、ℓ=Σexp(s−m)、u=Σexp(s−m)v。兩組的 m 不同，分母不能直接相加。先令 M=max(m₁,m₂)，由 exp(s−M)=exp(s−m)exp(m−M) 得到下列程式，摘自 `reference/attention.py::merge`。

```python
m = max(a[0], b[0])
x, y = np.exp(a[0] - m), np.exp(b[0] - m)
return m, x*a[1] + y*b[1], x*a[2] + y*b[2]
```

`workloads/synthetic.py::example` 用 logits [0, ln2, ln4]、V=[1,4,10]。bank 0 的狀態為 (ln2,1.5,4.5)，bank 1 為 (ln4,1,10)。前者乘 0.5，後者乘 1，所以 ℓ=1.75、u=12.25，答案 7。若把局部答案 3 和 10 平均會得到 6.5。空分區用 None 跳過，可避免 −∞ 減 −∞。`partitioned` 在每 tile 先做局部最大值，hybrid 直接更新中央狀態，pim 先在 bank 內合併再跨 bank 合併。實數推導等價，FP32 合併順序會帶來小誤差。

## 4　手算 byte ledger 和 latency

固定冷資料、L=4096、d=128、B=1、8 banks。完整掃描 2×4096×128×2 = 2,097,152 B。每個 bank 512 列。每次 multicast 只送一份 256 B 的 q，邏輯接收量 8×256。`link_bytes = qwire+metadata+outgoing+2*migrated`。下表只列外部鏈路。

|項目 B|Central|Hybrid|PIM|
|---|---:|---:|---:|
|K、V|2,097,152|1,048,576|0|
|FP32 scores|0|16,384|0|
|q 和描述符|16|384|384|
|8 組 (m,ℓ,u)|0|0|4,160|
|總計|2,097,168|1,065,344|4,544|

![外部流量](../results/figures/traffic.png)

左圖 x 是 context 長度，y 為 KiB 對數刻度。右表分解流量。只要每個 bank 都有工作，回傳向量數量即由 bank 數主導。內部讀取仍為 2 MiB。外部流量比不能直接當 speedup。

![時間分解](../results/figures/latency.png)

橫軸是每步 µs，縱軸為三種架構，色段代表重疊後仍需支付的時間。GB/s 採十進位，數值等於 B/ns。64 GB/s 時，PIM 每 bank 32 塊，有 31 次局部重縮放。每 bank 的 MAC 等效數為 512×128×2 + 31×2×129 = 139,070，除 16 得 8,691.875 ns。exp 的成本為 (512+62)/2 = 287 ns。相加 8,978.875 ns 是主要階段。bank 讀取 262,144/32 = 8,192 ns，在重疊假設下只曝露 256 ns。回傳 4,160/64 + 4,160/32 = 195 ns。跨 bank 合併 7×(48+258/32+2/32) = 392.875 ns。另加控制 260、請求 6、輸出 5 ns，共 10,093.75 ns。

## 5　把贏家和失敗條件一起報告

重跑 [README](../README.md) 的命令，查 [sweep.csv](../results/sweep.csv) 中 group=link。這是有條件的分析估算。

|共享 GB/s|Central µs|Hybrid µs|PIM µs|如何理解|
|---:|---:|---:|---:|---|
|64|33.182|17.336|10.094|中心搬 K/V 花太久|
|128|16.798|9.013|10.058|局部算 score 已足夠|
|256|8.606|8.757|10.041|集中運算避免局部負擔|

`experiments/boundaries.py` 只在已觀察到贏家改變的區間二分 30 次。[crossings.csv](../results/crossings.csv) 中為 113.6583 及 251.2791 GB/s。這些小數是二分精度。依模型精度可概括為約 114 與 251 GB/s。把 merge 固定成本提高到約 1,083 ns 時，預設條件的優勝路徑也會改變。equal_mac 預設關閉，局部硬體是附加資源，尚無等面積或等功耗保證。

![映射與回本](../results/figures/mapping.png)

圖上標示的 **28 步** 只比較同一個 bank-local 引擎的兩種配置。若原本允許改用更快的 hybrid 執行，應與這個替代方案比較，此時需要 **36 步** 才回本。兩個比較都包含一次搬移成本，差別是原本每步花的時間。

左圖按 bank ID 查看活躍列，右圖 x 是重複使用同一 trace 的步數，y 是每步平均 µs。刻意偏載時 stripe 最忙有 512 列，aware 降到 145。原先最佳路徑為 hybrid stripe 8,752.432 ns，aware PIM 穩態 3,945.112 ns，含一次搬移的首步 175,209.112 ns。額外成本 171,264 ns，除以每步淨省 4,807.32 ns，取第一個嚴格有利的整數為 36。若只用 8 次，較好的 layout 仍會輸。相對 central stripe 是 31 次，不能拿較弱對照代替真正贏家。

`experiments/run.py::errors` 用 11 個長度、3 個 seed 和 3 條路徑，對 FP64 共 99 組，最大絕對誤差 1.5611×10⁻⁷。門檻為 2×10⁻⁵ + 2×10⁻⁵|ref|。另有 73 項 pytest、4 次舊 KV 最新列交叉比對。162 組 paired scenarios 含重複 controls，486 rows 並非 486 組獨立 workload。正確性表、掃描表與五個交叉點逐欄吻合舊資料。見 [驗證](validation.txt)。

## 6　RTL 證明的範圍

`rtl/dot.v` 中 `dual_dot` 依 in_bank 選一條 FIFO，tag 保留回應身份。`dot_bank` 在 busy 期間以 {base,idx} 讀同步 BRAM，用 delayed 對齊 q 的元素。8-bit Q1.7 相乘是 16-bit，擴展符號後累加至 20-bit。最極端的 (−128)²×16 = 262,144 超過 19-bit signed 的最大正值 262,143，這就是保留第 20 bit 的原因。除以 2¹⁴ 後實數為 16。設定和向量在一批要求中須保持固定。

`wire space = !out_valid || out_ready;` 保護被擋住的輸出。仲裁器只在真的被接受時更新優先權。`rtl/tb.sv` 以輸入握手記錄 issued，輸出握手時計算差。隔離案例為 20 cycles，其中 16 次乘加以外還有入列、啟動、同步讀取管線與輸出交握。66 筆送入、66 筆回收，539 次 full stall、112 次 output stall、48 次競爭。它驗證兩個銀行的局部 dot 與控制，不驗證八個 bank 的整個 attention。

原始 Vivado 2026.1 使用 xc7a35tcpg236-1、10 ns clock、OOC。349/349 nets 完成，0 routing errors，328 LUT、142 FF、2 RAMB18、0 DSP。setup +0.156 ns，hold −0.129 ns，54 個端點違規，總計 −4.337 ns。routing 成功但 timing 未收斂。先分辨 I/O 約束及短資料路徑，核對 clock skew 與 min delay，再做 hold 修復並重驗 setup。延長時脈週期通常不能解決同一邊緣的 hold。沒有新 route、實板或 DRAM-PIM 量測。

## 7　研究延伸

**可反駁假設**　若 bank 熱度是前幾個 step 的延遲觀測，用過往資料估計剩餘重用次數，僅在預測累計節省超過遷移成本時重排，可能比固定 stripe 和每步重排都好。以未參與調參的 trace 掃偏載持續長度、量測每步總時間與錯誤搬移率，再以 DRAM 指令模擬器驗證排隊。若改善只在知道未來的 oracle 上存在，則不支持部署。完整 softmax RTL、可綜合 reducer、MiniIR mapping 都屬下一階段。
