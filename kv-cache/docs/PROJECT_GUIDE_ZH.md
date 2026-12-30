# KV Cache｜同樣服務 24 個請求，為什麼少搬了 59.5 GiB？

## 1　先看一個 token 的生命週期

推論先對 prompt 做 prefill，再逐步 decode。新 query 只需要新的一列 Q，但仍要參照歷史 K、V。把過去的投影留在記憶體可省掉重算，代價是上下文和同時存活的請求都會佔空間。假設兩個完全不同的問題都以同一段長文件開頭，繼續為兩份相同 prefix 各存一套 KV，會讓容量更早耗盡。若問題都很短、背景不共用，管理索引與引用的成本可能反而更大。

此專案把「答案算得對嗎」和「資料搬多少」拆成兩個能獨立驗證的問題。NumPy 真的算向量。C++ replay 的輸入是事件和 block 數量，輸出是配置、拒絕、搬移與失敗計數。兩條路徑不串成完整的 LLM server。

## 2　規格與位元組

單頭功能路徑的投影輸入為 token × feature，Q 是 [新列數,d]，K、V 是 [累積長度,d]。注意力輸出為 [新列數,d]，權重為 [新列數,累積長度]。`python/attention_prototype.py` 中 `KVCache.append` 先計算 start 和 end，檢查容量，寫入新切片後執行

```python
result = _causal_attention(q, self._keys[:end], self._values[:end])
```

若已存三列、這次再加兩列，query 的絕對位置是 3、4。`query_start = key_count - q.shape[0]` 得到 3，第一個新 query 看不到位置 4。softmax 前先減每列最大值。可在 `tests/test_attention_prototype.py` 比對增量與完整 forward。若直接套一張從位置 0 起算的三角遮罩，chunk decode 就會漏掉前文。

容量模型假設 32 層、8 個 KV heads、每頭 128 維、每元素 2 B。每 token 佔 2 × 32 × 8 × 128 × 2 = 131,072 B。首項 2 是 K 和 V。GQA 要用 KV 頭數。每個 block 128 tokens，故為 16,777,216 B = 16 MiB。129 tokens 佔兩塊，最後一塊有 127 個空位。連續陣列預留最大長度會浪費未用容量，固定頁面則有最後一頁碎片與查表成本。

## 3　從事件到硬體概念

```mermaid
flowchart TD
  A["workload_generator.py"] --> B["CONFIG / PREFIX_INSERT / ADMIT_REQ"]
  B --> C["block_manager_cli.cpp"]
  C --> D["sequence → logical index → physical slot"]
  D --> E["Free list and LRU per tier"]
  E --> F["Allocate / migrate / swap"]
  F --> D
  C --> G["Counters → memory_tiers.py → CSV"]
```

1. `python/simulator.py::main` → `run_all_experiments` → `run_experiment_d`。`python/workload_generator.py::write_replay_trace` 產生固定 trace。`replay_scenario_cpp` 以同一檔案搭配不同 policy 啟動 CLI。C++ 方便對 ownership 和更新順序做細緻檢查，Python 負責 sweep 與繪圖。
2. 打開 `results/simulated/traces/shared_prefix_rag.trace`。`CONFIG 128 16777216 448 512 2048` 的後三個數字是 HBM、Host、CXL 的可用 slot，分別 7、8、32 GiB。這是 S3 可用預算，需與 `configs/memory_tiers.json` 內的裝置總容量分開。
3. `cpp/src/kv_block_manager.cpp` 內 `pop_free_block` 拿實體位置，block table 讓同一序列的連續邏輯編號可以散在不同槽。`append_tokens` 先填尾塊。以 token 257 為例，從 0 開始的 block 編號為 2，offset 為 1。
4. 先插入 32 個共享塊。`find_prefix_block` 查表，`attach_prefix_block` 將實體 ID 放入請求的表。引用由 0 變 1 時從 unpinned LRU 移除。`release_sequence` 必須扣回引用，歸零才重新取得淘汰資格。pin 保證存活，不保證固定在某一個位址。雜湊 ID 由 trace 給定，沒有生產環境所需的模型版本、租戶隔離與內容驗證。
5. `prepare_sequence_for_decode` 逐塊 `reload_block_to_hbm`。先看序列能否整體放進 HBM。壓力下以 LRU 選 victim，offload 到下層，必要時 `swap_blocks` 交換擁有者並同步修正 table 和共享參照。兩層皆滿時，先配置目標再釋放來源會無法前進。交換能處理這個狀態，真實硬體仍需安排 staging 與一致性。
6. 模擬器用方向計數換算 bytes。`python/memory_tiers.py::_hop_time_ms` 執行 `setup_ms = (num_transfers * setup_latency_us) / 1_000.0`，再加 B × contention ÷ (GB/s × 10⁹) × 1000。預設一個 16 MiB HBM ↔ host 傳輸約 0.015 + 0.69905 = 0.71405 ms。經 host 往 CXL 再加約 0.030 + 1.04858 ms。這是串行、無競爭的指定假設。調高 overlap 只影響時間估值。

## 4　如何重做與解讀

照 [README](../README.md) 在新工作副本先建 C++ 再 pytest。第一次在未建置的副本執行有 21 項通過、1 項因缺 CLI 失敗，建置後 22 項通過。CTest 有兩個目標，其中管理器含 13 個案例。`configs/model_config.json` 控制模型，A 掃 context，B 看 batch，C 掃 CXL 頻寬和 setup，D 對照 replay。驗收順序是先看拒絕和失敗，再看搬移，最後才看時間。

![固定工作量下的跨層流量](shared.svg)

圖的橫軸是累計邏輯 GiB，縱軸是 scenario 和 policy。資料來自 [12 列 CSV](../results/simulated/exp_d_policy_comparison.csv)，兩組三層策略皆 24 admitted、48 successful、0 failed。S3 為 4,096 共享 + 4,032 私有 + 2 decode tokens。每請求 64 塊，未共享 24 × 64 = 1,536 塊。共享後 32 + 24 × 32 = 800 塊。共享省掉 736 塊即 11.5 GiB，低於 15 GiB 的 HBM + host 總額，peak CXL slots 577 → 0。

|S3 模式|offload|reload|相加乘 16 MiB|估算搬移時間|
|---|---:|---:|---:|---:|
|三層、私人副本|4,160|3,072|113 GiB|9,098.66 ms|
|三層、共享|1,888|1,536|53.5 GiB|2,444.91 ms|

59.5 ÷ 113 = 52.65%。這是多次來回的累積差，與容量差不同。`prefix_hit_count` 為 1,536，是 24 × 32 次成功 find 加上相同次數的 attach。它不能當命中率。S2 沒有 prefix，兩者皆 113 GiB。HBM-only 只有 7 個獲准，不能拿零搬移當優勝。這裡也無法單獨辨識 sharing 與 pinning 各貢獻多少。

`results/measured/windows_quick.csv` 的 sequential_read 在 16 KiB 和 64 MiB 分別為 111.22 和 26.33 GB/s。舊檔為 64.46 和 25.91。quick 使用 1 次暖機、3 次取樣，舊檔為 3、11，讀取工作總量和編譯設定也可不同。小工作集受快取和頻率影響，別用它校準 CXL。重播的 12 筆資料逐欄一致，見 [驗證輸出](validation.txt)。

## 5　可否延伸為研究

假設當 reuse distance 接近 HBM 可容納的活躍 block 數時，依未來一輪 decode 的需求做保留，能降低反覆 reload。先採固定 LRU 和無共享對照，改動 prefix 的重用距離、共用比例和到達順序，讓所有策略承擔相同請求。比較每成功 token 的 transfer bytes、拒絕、p95 延遲和額外 metadata。若新策略只靠拒絕長序列改善，或排程成本抵消節省，就否定假設。先做 trace replay，再用獨立硬體鏈路資料校準，最後才進入 serving 測試。
