# HANDOFF — DWT vs CNN 前處理實驗

給本地 agent。環境建置（安裝套件、CUDA、沙盒）不在這份文件裡；從「環境已經能跑 `python run.py` 且 GPU 可用」開始。

照順序做。每完成一項就把狀態改成 ✅ 並附一行結果；失敗寫 ❌ 加錯誤摘要，不要靜默跳過。所有指令在 repo 根目錄執行。

## 現況（2026-12-16）

- `main` = `claude/happy-pasteur-wxss9e` = commit c03cb76：專題分支 `dwt_versus_cnn_preprocessing` 加上上游 thuml/Time-Series-Library main（已合併），再加上以下專題程式碼。
- 專題程式碼：
  - `models/DWT.py`（已修 bug）、`models/CNN.py`（可學習雙分支濾波器）、`layers/MultiRes_Branch.py`；
  - `scripts/dwt_vs_cnn/`：`run_matrix.py`（實驗矩陣）、`collect_results.py`（彙整與檢定）、`spectral_stats.py`（頻譜統計）；
  - `gui/`：節點編輯器與實驗排程器；`models/Graph.py` 加 `layers/graph_spec.py`，可以執行 GUI 畫的任意圖（形狀工具、各頻段不同 backbone）；
  - `scripts/run_script.py`：不用改 .sh 就能跑上游的範例腳本。
- 雲端只在 CPU 和合成資料上驗證過：所有單元測試、GUI 測試、run.py 端到端都能跑。**真實資料集與 GPU 都還沒跑過。**
- 114 上專題報告的數字是用修正前的程式碼跑的，**不可與新結果混用**。

## 已修的 bug（修正前的結果受影響）

模型層的審查與修正（Pyraformer、ProbAttention/Informer、TimeMixer、TSMixer）見 `doc/model_audit.md`。**TSMixer 現在預設帶 RevIN（論文設定）**，所以 TSMixer 的 `base` 已經有正規化；舊報告的 TSMixer baseline 沒有。

1. `features=MS` 時反正規化用了全部通道的 mean/std，輸出形狀變成 `[B, pred, enc_in]` 而不是 `[B, pred, 1]`（不報錯的靜默錯誤）。
2. `label_len` 大於子頻段長度時（例如 ILI `seq_len=36, label_len=36`），decoder 輸入建不起來。
3. wavelet / level 寫死在程式裡（`db2`、1），現在可以用 `--wavelet`、`--dwt_level` 調整。
4. `run.py` 的 `--seed` 從來沒生效（永遠用 2021），現在會套用。
5. CNN 從 db2 初始化但 kernel 不是 4 時，建模型會崩潰；現在 GUI 會先擋下。

## 任務清單

### 實驗

| # | 任務 | 指令 / 做法 | 狀態 |
|---|---|---|---|
| T1 | 單元測試 | `python tests/test_multires.py`（應印出 9 行 `ok`）；`python -m pytest -q tests/test_graph.py tests/test_graph_spec.py tests/test_gui.py tests/test_collect.py tests/test_run_script.py` | ⬜ |
| T2 | 資料集 | 放到 `./dataset/`（本機沒有的檔案，TSLib 會改從 huggingface.co 下載）。確認這些檔案都在：`ETT-small/ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv`、`exchange_rate/exchange_rate.csv`、`weather/weather.csv`、`illness/national_illness.csv` | ⬜ |
| T3 | 計時 | `python scripts/dwt_vs_cnn/run_matrix.py --datasets ETTh1 --pred_lens 96 --seeds 2021`，共 20 個 run。記下每個 backbone × 變體的耗時，估算 T4 的總時數，寫在下方「計時結果」 | ⬜ |
| T4 | **P0 主實驗**（1200 runs） | `python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going` | ⬜ |
| T5a | 頻率特性 | `python scripts/dwt_vs_cnn/spectral_stats.py` | ⬜ |
| T5 | 彙整 P0 | `python scripts/dwt_vs_cnn/collect_results.py`，把 `results_dwt_vs_cnn/summary.md` 貼到下方「最新結果」 | ⬜ |
| T6 | P1：ETTm1/ETTm2 | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1 --keep_going` | ⬜ |
| T7 | P1 消融：plain（不正規化、不轉換、不傳時間特徵）、無 norm 的 DWT、隨機初始化的 CNN | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1_ablation --keep_going` | ⬜ |
| T8 | 再彙整並 commit 結果 | 重跑 T5；commit `results_dwt_vs_cnn/`、`result_long_term_forecast.txt`、`cost_long_term_forecast.txt`（不要 commit `checkpoints/`、`results/`、`test_results/`） | ⬜ |

實驗規則：
- 每個 run 的參數量、每 epoch 秒數、GPU 峰值記憶體會寫進 `cost_long_term_forecast.txt`。
- 某個 run 失敗（OOM 等）就讓 `--keep_going` 繼續跑，最後把失敗清單貼到下方。Transformer/Autoformer 在 pred_len 720 OOM 時，該 backbone 的**所有變體**都改用 `--batch_size 16` 重跑同一組，並在下方註明（同一個比較裡的超參數必須一致）。
- 不要改超參數預設值（batch 32、epoch 10、patience 3、lr 1e-4、seq_len 96，ILI 用 36）。如需改，所有變體一起改並記錄。
- `run_matrix.py` 會略過 `result_long_term_forecast.txt` 裡已有的 run，可以隨時中斷再續跑。
- `checkpoints/` 很大，T5 跑完後可以刪。

### GUI

| # | 任務 | 做法 | 狀態 |
|---|---|---|---|
| G1 | GUI 本機驗證（可以和 T3 一起做） | `python gui/server.py --open`。在畫布接 DWT 範本 → 加入排程 → 確認排程器顯示 epoch 進度、loss 曲線和 log；暫停排程時用 `nvidia-smi` 確認行程停住；完成後「預測檢視」讀得到 pred/true。再排一個「每頻段不同 backbone」範本，確認是用 `--model Graph` 跑完。最後用手機或縮窄的視窗看一次版面 | ⬜ |
| G2 | GUI 產生的指令要帶 `--num_workers` | `gui/runs.py:build_runs` 沒有傳 `--num_workers`，所以會用 run.py 的預設 10，記憶體小的機器容易 OOM。改成和 `run_matrix.py` 一樣預設 4，在 `tests/test_gui.py` 補一個斷言，然後跑 `python -m pytest tests/test_gui.py` | ⬜ |
| G3 | Graph 模型的 GPU 驗證 | 用 G1 排的 Graph job 確認在 GPU 上跑完、沒有裝置不一致的錯誤。Graph 的結果在 `collect_results.py` 裡是變體 `graph+g<雜湊>`，**不要**和 P0 主表混在一起 | ⬜ |

### 文件

| # | 任務 | 做法 | 狀態 |
|---|---|---|---|
| D1 | 論文對照 | `doc/model_audit.md` 第三節每個 ⬜ 的模型：讀上游 README 連結的論文（arXiv / OpenReview），和 `models/<名稱>.py` 比對架構、正規化、預設超參數。把 ⬜ 改成 ✅ 或 ❌，附差異說明；確定是 bug 的另外修並寫進第一節。先做專題會用到的五個 backbone（DLinear、TSMixer、Transformer、Autoformer、iTransformer）和 WPMixer | ⬜ |
| D2 | 報告修正（不用等結果的部分） | 照 `doc/report_review.md` 的 B（方法描述與實際程式不一致）、C（引用）、D（用詞與寫作）改報告草稿。B 的 batch/patience 要先等使用者決定（見「待決事項」） | ⬜ |
| D3 | 報告修正（要等結果的部分） | T5 跑完後照 `doc/report_review.md` 的 A 改結論：小波的貢獻看 `dwt` 對 `norm`；表格報 3 個 seed 的平均±標準差和 Wilcoxon p 值；頻譜統計和 Spearman ρ；成本數據 | ⬜ |

## 待決事項（需要使用者決定）

- 報告寫 batch 128 / patience 5，但舊腳本實際用 TSLib 預設的 batch 32 / patience 3。目前的實驗矩陣沿用舊腳本的實際值。要對齊報告就得所有變體一起重跑。
- Windows 上「暫停排程」只會等目前的 run 結束（POSIX 才有 SIGSTOP）。

## 計時結果（T3 填寫）

（空）

## 失敗的 run（T4、T6、T7 填寫）

（空）

## 最新結果（T5 填寫）

（空）
