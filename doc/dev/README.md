# 開發文件索引

改功能前先看這裡：每個功能一行簡介和它的文件。每份功能文件都有同樣的段落：**用途**、**檔案**、**怎麼運作**、**改動時要一起改的地方**、**測試**、**已知限制**。

研究本身的文件在上一層 `doc/`（模型審查、論文重跑、報告修正清單），任務進度在根目錄的 `HANDOFF.md`。

## 功能地圖

| 功能 | 一句話 | 主要檔案 | 文件 |
|---|---|---|---|
| 整體架構 | `run.py` → Exp → 模型 → 結果檔；model_id 與 setting 的命名規則 | `run.py`、`exp/`、`data_provider/` | [architecture.md](architecture.md) |
| DWT / CNN 包裝器 | 在任何 backbone 前後加 DWT（或可學習濾波器組）與 instance norm；專題的核心 | `models/DWT.py`、`models/CNN.py`、`layers/MultiRes_Branch.py` | [multires.md](multires.md) |
| 實驗矩陣與彙整 | 批次跑 資料集×backbone×變體×seed，彙整成表、檢定、相關分析 | `scripts/dwt_vs_cnn/` | [experiments.md](experiments.md) |
| 基準模型 | Naive / SNaive / Mean，在同樣的測試視窗上算分，當相對指標的分母 | `scripts/baselines.py` | [baselines.md](baselines.md) |
| 資料集表與上傳 | 內建資料集和使用者上傳 CSV 的單一清單 | `scripts/dataset_table.py` | [datasets.md](datasets.md) |
| 資料特性 | 趨勢、季節、平穩性、漂移、高頻占比等，回答「什麼情況下 DWT 有效」 | `scripts/data_traits.py` | [data-traits.md](data-traits.md) |
| 機率預測 | 在任何點預測模型外包分布頭，報 CRPS 和區間覆蓋率 | `models/Prob.py` | [probabilistic.md](probabilistic.md) |
| GUI 總覽 | 單頁節點編輯器 + 本機 API 伺服器；示範模式與連線模式 | `gui/static/index.html`、`gui/server.py`、`gui/runs.py` | [gui.md](gui.md) |
| 節點圖與 Graph 模型 | 畫布上的任意圖 → 形狀檢查 → `--model Graph` 執行 | `layers/graph_spec.py`、`models/Graph.py` | [gui-graph.md](gui-graph.md) |
| 排程器 | 多執行槽（多 GPU）跑 run.py、解析進度、保存佇列 | `gui/scheduler.py`、`gui/fake_run.py` | [scheduler.md](scheduler.md) |
| 匯出／匯入 | 一個 JSON 存整個實驗；不開 GUI 也能照檔案跑 | 頁面 `exportExp`/`importExp`、`scripts/run_experiment.py` | [export-import.md](export-import.md) |
| 新手導覽 | 首次開啟的互動導覽，可跳過、可重看 | 頁面 `TOUR` | [tour.md](tour.md) |
| 上游模型與論文重跑 | 上游模型的審查、移植的新模型、論文數字重跑 | `scripts/reproduce.py`、`scripts/paper_checks.py` | [replays.md](replays.md) |
| 測試 | 每個測試檔測什麼、怎麼跑、CI 跑哪些 | `tests/` | [testing.md](testing.md) |

## 跨功能的約定

- **model_id 是所有結果的主鍵**：`<資料集>_<seq_len>_<pred_len>_<backbone>_<變體>_s<seed>[_cfg-<標籤>]`。`run_matrix.py`、GUI、`baselines.py` 產生它，`collect_results.py`、GUI 的結果比較和「已完成」判斷都靠它。改命名規則要同時改這幾處，見 [architecture.md](architecture.md#model_id)。
- **瀏覽器送來的值不能直接進命令列**：一律經過 `gui/runs.py:normalize` 或 `layers/graph_spec.py:clean` 驗證。
- **形狀規則有兩份**：`layers/graph_spec.py` 和頁面的 `T` 目錄，要一起改（有測試比對）。
- **伺服器只綁 127.0.0.1**、檢查 Host、只收 JSON POST，因為它會啟動行程。

## 文件維護規則

1. 改了功能，就在同一個 commit 裡更新它的文件；新增功能就在上表加一行並開新文件（照上面六個段落）。
2. 文件寫「現在的程式是怎樣」，不寫進度。進度、結果和待辦只寫在 `HANDOFF.md`。
3. 回答「某件事做了沒」之前先查 `HANDOFF.md`，不要憑記憶。
4. 文件裡提到的函式或旗標改名時，用 `grep -rn <舊名> doc/ CLAUDE.md README.md` 找出所有引用。
