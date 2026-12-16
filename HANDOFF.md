# HANDOFF — DWT vs CNN 前處理實驗

給本地 agent：照下面順序執行。每完成一項就把狀態改成 ✅ 並附上一行結果；失敗就寫 ❌ + 錯誤摘要，不要靜默跳過。
所有指令都在 repo 根目錄執行。

## 現況（2026-12-16）

- 分支 `claude/happy-pasteur-wxss9e` = `dwt_versus_cnn_preprocessing` + 上游 thuml/Time-Series-Library main（已合併，衝突已解）。
- `models/DWT.py` 已修正（見下方「已修的 bug」），新增 `models/CNN.py`（可學習雙分支濾波器）、`layers/MultiRes_Branch.py`、`tests/test_multires.py`、`scripts/dwt_vs_cnn/{run_matrix.py, collect_results.py}`。
- 雲端只跑過 CPU + 合成資料的煙霧測試（單元測試全過、run.py 端到端可跑、collect_results 可產表）。**真實資料集與 GPU 尚未跑過。**
- 舊報告（114 上專題）的數字是用修正前的程式碼跑的，**不可與新結果混用**。

## 已修的 bug（修正前的結果受影響）

模型層面的審查與修正（Pyraformer、ProbAttention/Informer、TimeMixer、TSMixer）見 `doc/model_audit.md`。**TSMixer 現在預設帶 RevIN（論文設定）**，所以 TSMixer 的 `base` 已經有正規化；舊報告的 TSMixer baseline 沒有。

1. `features=MS` 時反正規化用了全部通道的 mean/std，輸出形狀變成 `[B, pred, enc_in]` 而不是 `[B, pred, 1]`（不報錯，靜默錯誤）。
2. `label_len` 大於子頻帶長度時（例如 ILI `seq_len=36, label_len=36`）decoder 輸入建立失敗。
3. wavelet / level 寫死在程式裡（`db2`, 1），現在可用 `--wavelet`、`--dwt_level` 調整。
4. `run.py` 的 `--seed` 從未生效（永遠用 2021），現在會套用。

## 任務清單

| # | 任務 | 指令 | 狀態 |
|---|---|---|---|
| T0 | 環境：裝依賴、確認 GPU | `pip install -r requirements.txt`；`python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` | ⬜ |
| T1 | 單元測試 | `python tests/test_multires.py`（應印出 9 行 `ok`） | ⬜ |
| T2 | 資料集 | 下載 TSLib 資料到 `./dataset/`（本機沒有的檔案，TSLib 會改從 huggingface.co 下載），確認存在：`ETT-small/ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv`、`exchange_rate/exchange_rate.csv`、`weather/weather.csv`、`illness/national_illness.csv` | ⬜ |
| T3 | 計時 | `python scripts/dwt_vs_cnn/run_matrix.py --datasets ETTh1 --pred_lens 96 --seeds 2021` → 20 個 run，記下每個 backbone × 變體的耗時，估算 T4 總時數並寫在下方 | ⬜ |
| T4 | **P0 主實驗**（1200 runs） | `python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going` | ⬜ |
| T5a | 頻率特性 | `python scripts/dwt_vs_cnn/spectral_stats.py`（需要 T2 的資料） | ⬜ |
| T5 | 彙整 P0 | `python scripts/dwt_vs_cnn/collect_results.py`，把 `results_dwt_vs_cnn/summary.md` 的內容貼到下方「最新結果」 | ⬜ |
| T6 | P1：ETTm1/ETTm2 | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1 --keep_going` | ⬜ |
| T7 | P1 消融：plain（只去掉時間特徵）、無 norm 的 DWT、隨機初始化 CNN | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1_ablation --keep_going` | ⬜ |
| G1 | GUI 本機驗證（可與 T3 一起做） | `python gui/server.py --open`：在畫布接 DWT 範本 → 加入排程 → 確認排程器顯示 epoch 進度、loss 曲線、log；暫停排程時 `nvidia-smi` 看得到行程停住；完成後「預測檢視」讀得到 pred/true；再排一個「每頻段不同 backbone」範本，確認用 `--model Graph` 跑完。另外用手機或縮窄視窗看一次版面 | ⬜ |
| T8 | 再彙整、commit 結果 | 重跑 T5；commit `results_dwt_vs_cnn/` 與 `result_long_term_forecast.txt`（不要 commit `checkpoints/`） | ⬜ |

規則：
- 每個 run 的參數量、每 epoch 秒數、GPU 峰值記憶體會寫進 `cost_long_term_forecast.txt`；T8 時一起 commit。
- 某個 run 失敗（OOM 等）時用 `--keep_going` 繼續，最後把失敗清單貼到下方。Transformer/Autoformer 在 pred_len 720 OOM 時，該 backbone 全部變體改用 `--batch_size 16` 重跑**同一組**，並在下方註明（同一比較內超參數必須一致）。
- 不要改超參數預設值（batch 32、epoch 10、patience 3、lr 1e-4、seq_len 96 / ILI 36）。如需改，所有變體一起改並記錄。
- `run_matrix.py` 會略過 `result_long_term_forecast.txt` 裡已有的 run，可以隨時中斷再續跑。
- `checkpoints/` 很大，跑完 T5 後可刪除。

## 待決事項

- GUI（`gui/`）：排程器一次跑一個 run。非固定結構的圖（各頻段不同 backbone、形狀工具）用 `models/Graph.py` 執行，雲端只在 CPU + 合成資料上跑過；真實資料與 GPU 尚未驗證，結果要和 dwt/cnn 主實驗分開看（variant 是 `graph+g<雜湊>`）。Windows 上「暫停排程」只會等目前的 run 結束。
- 論文對照尚未完成（雲端讀不到論文），見 `doc/model_audit.md` 第四節。本地 agent 若能上網，可照該表逐一核對。
- 報告的修正清單見 `doc/report_review.md`。

- 報告寫 batch 128 / patience 5，但舊腳本實際用 TSLib 預設 batch 32 / patience 3。本矩陣沿用舊腳本的實際值；若要對齊報告，需使用者決定。
- Docker：`Dockerfile` 的 `PYTHONPATH=/workspace/Time-Series-Library` 與實際路徑 `/workspace` 不符（目前不影響，因為從 repo 根目錄執行）。

## 計時結果（T3 填寫）

（空）

## 最新結果（T5 填寫）

（空）
