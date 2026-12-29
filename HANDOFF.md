# HANDOFF — DWT vs CNN 前處理實驗

給本地 agent。環境建置（安裝套件、CUDA、沙盒）不在這份文件裡；從「環境已經能跑 `python run.py` 且 GPU 可用」開始。

照順序做。每完成一項就把狀態改成 ✅ 並附一行結果；失敗寫 ❌ 加錯誤摘要，不要靜默跳過。所有指令在 repo 根目錄執行。

## 現況（2026-12-22）

- 工作分支 `claude`（從 `main` 579051b 開出，Claude 的工作都在這裡，`main` 由使用者合併）。`main` = 專題分支 `dwt_versus_cnn_preprocessing` + 上游 thuml/Time-Series-Library main + 以下專題程式碼 + codex 的模型審查與論文重跑（579051b）。舊的 `claude/happy-pasteur-wxss9e` 已併入 `main` 並刪除。
- 本機：GTX 1660 Ti 6 GiB。
- 專題程式碼：
  - `models/DWT.py`（已修 bug）、`models/CNN.py`（可學習雙分支濾波器）、`layers/MultiRes_Branch.py`；
  - `scripts/dwt_vs_cnn/`：`run_matrix.py`（實驗矩陣）、`collect_results.py`（彙整與檢定）、`spectral_stats.py`（頻譜統計）；
  - `gui/`：節點編輯器與實驗排程器；`models/Graph.py` 加 `layers/graph_spec.py`，可以執行 GUI 畫的任意圖（形狀工具、各頻段不同 backbone）；
  - `scripts/run_script.py`：不用改 .sh 就能跑上游的範例腳本。
- 資料集齊全（`python scripts/fetch_replay.py`，SHA-256 記在 `scripts/replay_data.json`）。GPU 上已跑過 codex 的論文重跑和 T3。
- 114 上專題報告的數字是用修正前的程式碼跑的，**不可與新結果混用**。
- P0 主實驗（T4）3 個 seed 全部跑完，T5 正式彙整完成。下一步：D3 依新結果改報告 A 節（動 Drive 前先問使用者）；T6、T7（P1）；T8 commit 結果檔。

## 已修的 bug（修正前的結果受影響）

模型層的審查與修正（Pyraformer、ProbAttention/Informer、TimeMixer、TSMixer）見 `doc/model_audit.md`。**TSMixer 現在預設帶 RevIN（論文設定）**，所以 TSMixer 的 `base` 已經有正規化；舊報告的 TSMixer baseline 沒有。

1. `features=MS` 時反正規化用了全部通道的 mean/std，輸出形狀變成 `[B, pred, enc_in]` 而不是 `[B, pred, 1]`（不報錯的靜默錯誤）。
2. `label_len` 大於子頻段長度時（例如 ILI `seq_len=36, label_len=36`），decoder 輸入建不起來。
3. wavelet / level 寫死在程式裡（`db2`、1），現在可以用 `--wavelet`、`--dwt_level` 調整。
4. `run.py` 的 `--seed` 從來沒生效（永遠用 2021），現在會套用。
5. CNN 從 db2 初始化但 kernel 不是 4 時，建模型會崩潰；現在 GUI 會先擋下。

模型層（2026-12-16 補充審查，`claude` 分支 9b79b9e；見 `doc/model_audit.md` 第四節）：PatchTST 補上論文的可學習位置編碼與層內 BatchNorm；FEDformer 的 Wavelets 版本原本無法從命令列啟用，modes/L 改為論文的 64/3；WPMixer 補上論文的兩層 RevIN（帶仿射參數）和 SmoothL1；TiDE 的殘差區塊原本共用權重；Crossformer 多了一個不在論文裡的 sin/cos 位置編碼，填補和輸出截取方向和論文相反；MICN 缺 mean 模式。**這些模型在此之前的分數（含 `doc/reproduction.md` 的 PatchTST、WPMixer、FEDformer）都是舊程式跑的。** 專題的五個 backbone 不受影響。

## 任務清單

### 實驗

| # | 任務 | 指令 / 做法 | 狀態 |
|---|---|---|---|
| T1 | 單元測試 | `python tests/test_multires.py`（應印出 9 行 `ok`）；`python -m pytest -q tests/test_graph.py tests/test_graph_spec.py tests/test_gui.py tests/test_collect.py tests/test_run_script.py` | ✅ 9 ok；pytest 48 passed（2026-12-16） |
| T2 | 資料集 | 放到 `./dataset/`（本機沒有的檔案，TSLib 會改從 huggingface.co 下載）。確認這些檔案都在：`ETT-small/ETTh1.csv ETTh2.csv ETTm1.csv ETTm2.csv`、`exchange_rate/exchange_rate.csv`、`weather/weather.csv`、`illness/national_illness.csv` | ✅ `scripts/fetch_replay.py` 下載並驗證 |
| T3 | 計時 | `python scripts/dwt_vs_cnn/run_matrix.py --datasets ETTh1 --pred_lens 96 --seeds 2021`，共 20 個 run。記下每個 backbone × 變體的耗時，估算 T4 的總時數，寫在下方「計時結果」 | ✅ 20/20（iTransformer_cnn 先因 in-place 錯誤失敗，414a5c2 修正後補跑）；P0 估 5～11 天，見下方 |
| T4 | **P0 主實驗**（1200 runs） | `python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going` | ✅ 1200 個全部完成（12-22 21:47）。seed 2021：Autoformer 720 的 16 個用 batch 16；seed 2022、2023：Autoformer 720 的 32 個直接用 batch 16。12-20 背景程序因系統記憶體不足（使用者另開的 jupyter-lab 占 22 GiB）被停掉一次，475/800 時中斷，重啟後只補跑缺的 |
| T5a | 頻率特性 | `python scripts/dwt_vs_cnn/spectral_stats.py` | ✅ 12-19（另跑了 `data_traits.py`、`baselines.py`） |
| T5 | 彙整 P0 | `python scripts/dwt_vs_cnn/collect_results.py`，把 `results_dwt_vs_cnn/summary.md` 貼到下方「最新結果」 | ✅ 3 個 seed 正式彙整（2026-12-22），見「最新結果」 |
| T6 | P1：ETTm1/ETTm2 | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1 --keep_going` | 🔄 2026-12-29 開始，480 個 run 分三段：4 個 backbone 384 個；Autoformer pred 96/192/336 共 72 個；pred 720 用 batch 16 的 24 個 |
| T7 | P1 消融：plain（不正規化、不轉換、不傳時間特徵）、無 norm 的 DWT、隨機初始化的 CNN | `python scripts/dwt_vs_cnn/run_matrix.py --preset p1_ablation --keep_going` | ✅ 900 個全部完成（12-29 00:50），結果見「最新結果」的消融段落；Autoformer 720 的 36 個用 batch 16 |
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
| G1 | GUI 本機驗證（可以和 T3 一起做） | `python gui/server.py --open`。在畫布接 DWT 範本 → 加入排程 → 確認排程器顯示 epoch 進度、loss 曲線和 log；暫停單一實驗時用 `nvidia-smi` 確認行程結束、恢復後從頭重跑；完成後「預測檢視」讀得到 pred/true。再排一個「每頻段不同 backbone」範本，確認是用 `--model Graph` 跑完。最後用手機或縮窄的視窗看一次版面 | ⬜ |
| G0 | 拔掉全域「暫停排程」 | Windows 沒有 SIGSTOP，行為不一致；只保留單一實驗的暫停 | ✅ e17ab73 |
| G2 | GUI 產生的指令要帶 `--num_workers` | `gui/runs.py:build_runs` 沒有傳 `--num_workers`，所以會用 run.py 的預設 10，記憶體小的機器容易 OOM。改成和 `run_matrix.py` 一樣預設 4，在 `tests/test_gui.py` 補一個斷言，然後跑 `python -m pytest tests/test_gui.py` | ✅ `gui/runs.py:NUM_WORKERS`=4，頁面示範指令同步；`pytest tests` 232 passed, 1 skipped |
| G3 | Graph 模型的 GPU 驗證 | 用 G1 排的 Graph job 確認在 GPU 上跑完、沒有裝置不一致的錯誤。Graph 的結果在 `collect_results.py` 裡是變體 `graph+g<雜湊>`，**不要**和 P0 主表混在一起 | ⬜ |

### 文件

| # | 任務 | 做法 | 狀態 |
|---|---|---|---|
| D1 | 論文對照 | `doc/model_audit.md` 第三節每個 ⬜ 的模型：讀上游 README 連結的論文（arXiv / OpenReview），和 `models/<名稱>.py` 比對架構、正規化、預設超參數。把 ⬜ 改成 ✅ 或 ❌，附差異說明；確定是 bug 的另外修並寫進第一節。先做專題會用到的五個 backbone（DLinear、TSMixer、Transformer、Autoformer、iTransformer）和 WPMixer | 🔄 codex 完成第三節；Claude 補查出 4 個遺漏並修正（見上），`scripts/paper_checks.py` 26 個重跑：21 個完成，與論文差距多在 ±0.03 內（見 `doc/model_audit.md` 第四節）；FEDformer-f 720 空卡重跑完成（+0.000）；FEDformer-w ×4 在空的 6 GiB 卡上仍 OOM（batch 32 需要超過 5.4 GiB），需要更大的卡；Crossformer、MICN 由使用者提供 PDF 後核對完成（Crossformer 嵌入/填補/截取修正，MICN 補 mean 模式） |
| D2 | 報告修正（不用等結果的部分） | 照 `doc/report_review.md` 的 B（方法描述與實際程式不一致）、C（引用）、D（用詞與寫作）改報告草稿。B 的 batch/patience 要先等使用者決定（見「待決事項」） | ✅ 照實際值（batch 32、patience 3）改報告；B、C、D 全部完成，上傳為 Drive 的「專題_修正.docx」（原檔不動）。表 3.2 原檔沒有任何粗體，已刪掉「優於 baseline 者以粗體表示」；在 Word 裡按 F9 更新欄位不會改變編號 |
| D3 | 報告修正（要等結果的部分） | T5 跑完後照 `doc/report_review.md` 的 A 改結論：小波的貢獻看 `dwt` 對 `norm`；表格報 3 個 seed 的平均±標準差和 Wilcoxon p 值；頻譜統計和 Spearman ρ；成本數據 | ✅ 2026-12-23 依 3 個 seed 結果改寫並覆蓋 Drive 的「專題_修正.docx」（舊版移到垃圾桶，30 天內可還原）：研究方法新增四種變體說明與「原版本的問題與本次修正」（程式錯誤、正規化歸因、單次實驗無檢定、未回答緒論問題、成本無數據、設定不一致）；表 3.1／3.2 換成 3 個 seed 平均並刪掉 ETTm1／ETTm2 列（P1 未跑）與原本標示「優於 baseline」的底線；新增表 3.3–3.6（各變體平均、配對檢定、依模型拆開、成本）；圖 3.1／3.2 改成 dwt 對 base、dwt 對 norm；摘要、討論、結論改寫；運算環境改成 GTX 1660 Ti。2026-12-29 再加入 T7 消融：表 3.7（消融比較）、表 3.8（dwt_nonorm 對 plain 依模型），研究方法補三種消融變體，討論、摘要、結論各補一句，同樣覆蓋 Drive（前一版移到垃圾桶） |
| D4 | 新增模型（使用者要求，與專題無關） | 從作者程式移植 CycleNet、TQNet、SparseTSF、FITS、TimeBase、SOFTS、xPatch、TimeKAN、TimeBridge、DUET，見 `doc/model_audit.md` 第五節；`python scripts/paper_checks.py --cases CycleNet TQNet SparseTSF FITS TimeBase SOFTS xPatch TimeKAN TimeBridge` | ✅ 程式與 CPU 測試完成（`tests/test_added_models.py`）；9 個 ETTh1 論文對照完成（2026-12-19）：差距多在 ±0.01 內，TimeBase +0.020 最大（見 `doc/model_audit.md` 第五節）。DUET 的論文數字是 TFB 協定，不放進對照 |

### 功能改進（2026-12-18 使用者要求：參考 GitHub 上同類專案，六項全做，文件與導覽同步）

| # | 任務 | 做法 | 狀態 |
|---|---|---|---|
| F1 | Naive / SNaive / Mean 基準與相對指標（參考 darts、GIFT-Eval） | `scripts/baselines.py`；`collect_results.py` 的 `rel_mse`、幾何平均表；GUI 結果比較「相對 SNaive」與「計算基準」 | ✅ 驗證：SNaive 與 DataLoader 逐視窗算的結果一致（ETTh1 96：0.5122）。P0 seed 2021 的觀察：Exchange 幾乎所有模型都輸 SNaive（Naive 更好） |
| F2 | GUI 上傳自己的 CSV（參考 MATLAB Time Series Modeler） | `scripts/dataset_table.py`、`POST /api/datasets`、資料集節點的上傳區；導覽新增「用自己的資料」 | ✅ CPU 實跑：上傳的 CSV 經 GUI 產生的指令跑完 DLinear-dwt 1 epoch，baselines.py 也能算 |
| F3 | 實驗設定匯出／匯入（參考 BasicTS 的設定檔） | 標題列「匯出」「匯入」，格式 `tsgui-experiment` v1；`scripts/run_experiment.py` 不開 GUI 照檔案跑；導覽新增「匯出與匯入」 | ✅ 瀏覽器測試：匯出 → 換範本 → 匯入還原、壞檔被拒、run_experiment 的 model_id 與後端預覽一致 |
| F4 | 多 GPU／平行排程（參考 BasicTS） | GUI 排程器「執行槽」（`--gpus`、`--per_gpu`、`POST /api/slots`），每個 run 用 `CUDA_VISIBLE_DEVICES` 綁卡；`run_matrix.py --gpus --per_gpu` | ✅ 測試：4 個槽同時跑、各自拿到 0/0/1/1、縮減槽不中止 run、設定會保存；本機只有一張卡，多卡實機未測 |
| F5 | 資料特性面板（參考 TFB） | `scripts/data_traits.py`；GUI「資料特性」分頁與 `/api/traits`；`collect_results.py` 特性與增益的 Spearman | ✅ ADF p 值對得上臨界值（−2.86 → 0.050）。P0 seed 2021 線索（n=5，不是結論）：dwt 對 norm 的增益和水準漂移 ρ=1.0、通道相關 ρ=0.9 |
| F6 | 機率預測（參考 ProbTS） | `models/Prob.py` 分布頭（分位數／高斯／Student-t）包任何模型；訓練迴圈用 `prob_loss`，測試報 CRPS、80% 覆蓋率與寬度；GUI「預測型式」、預測檢視區間帶；`run_matrix.py --prob_head`；`collect_results.py` 機率表 | ✅ CPU 實跑 ETTh1 DLinear pred 96（lr 0.005、4 epoch）：quantile CRPS 0.309／覆蓋 0.76，gaussian 0.306／0.85，student_t 0.315／0.83（MAE 約 0.40）。高斯一開始用一般 NLL 會發散，改 β-NLL 加絕對 σ 下限後穩定。GPU 上的正式跑分還沒排 |

**功能改進之後的除錯（2026-12-18，使用者要求「找 bug 修到找不到為止」）**：4f13dd0、28a5ea9、f0ccb5e、90661b1、12e1af2、229ac58 和最後一個 commit。影響結果解讀的有三個：
- 結果比較原本每邊各自平均自己的預測長度，只跑了 96 的模型會被拿去和 SNaive 96–720 的平均比，看起來好很多。現在只比配對到的 run（`/api/compare`）。
- `collect_results.py` 把只差 seq_len 的 run 當重複刪掉，現在 KEY 含 seq_len。
- `run_matrix.py` 把 `_cfg-pq` 之類有標籤的 run 當成無標籤的已完成，跑過 `--prob_head` 後再跑點預測會整批跳過。

其餘：
- 上傳：鎖、BOM、`--target=` 一個 token、絕對路徑。
- API：非物件 JSON、型別錯誤回 400，其他錯誤回 500。
- 排程器：起不來的 run 標失敗；同一 model_id 不會同時跑兩份；`exp_basic` 不再覆寫排程器設的 `CUDA_VISIBLE_DEVICES`。
- 記憶體：baselines 分塊；Student-t 抽樣分通道；測試指標在裝置上算。
- Prob：轉交內層 `aux_loss`，拒絕 `--use_multi_gpu`。
- 匯入：參數型別強制轉換，防止 HTML 注入。
- traits 快取的暫存檔名改成唯一。

測試：`PW_CHROMIUM=/usr/bin/google-chrome python -m pytest -q tests` 結果 231 passed、1 skipped。CPU 實跑 quantile、student_t `--inverse`、gaussian MS 三種組合，CRPS 都低於 MAE；GPU 實跑 student_t 正常。

## 待決事項（需要使用者決定）

- （已決定，2026-12-16）batch/patience：沿用實際值 32/3，改報告文字。
- （已決定，2026-12-16）全域暫停：拔掉。

## 計時結果（T3 填寫）

2026-12-16，GTX 1660 Ti，ETTh1 96→96，seed 2021，batch 32。單一 seed，只看耗時，**MSE 不能當結論**。

| backbone | base | norm | dwt | cnn | 4 變體合計 |
|---|---|---|---|---|---|
| DLinear | 19 s / 0.396 | 20 s / 0.399 | 29 s / 0.414 | 30 s / 0.407 | 98 s |
| TSMixer | 27 s / 0.422 | 30 s / 0.422 | 44 s / 0.452 | 48 s / 0.452 | 149 s |
| Transformer | 162 s / 0.880 | 228 s / 0.548 | 359 s / 0.472 | 416 s / 0.525 | 1165 s |
| Autoformer | 314 s / 0.519 | 392 s / 0.574 | 508 s / 0.532 | 393 s / 0.494 | 1607 s |
| iTransformer | 35 s / 0.386 | 31 s / 0.382 | 49 s / 0.389 | （與 paper_checks 並行補跑）/ 0.396 | ≈164 s |

格式：耗時 / 測試 MSE。TSMixer 的 base 與 norm 幾乎相同，符合預期（base 已帶 RevIN）。

**P0 估計（1180 個 run）**：每個 seed 約 61 小時，3 個 seed 約 184 小時 ≈ 7.7 天（誤差範圍 5～11 天）。推估方式：以上表為基準，乘上各資料集訓練視窗數相對 ETTh1 的比例（ETTh2 1、Exchange 0.6、Weather 4.4、ILI 0.08；iTransformer 在 Weather 有 21 個 token 另外加權），再乘上預測長度的成本（Transformer/Autoformer 的 decoder 長度 label+pred 隨 pred_len 變長，96/192/336/720 約 1/1.6/2.5/5；其他約 1/1.1/1.3/1.8）。Transformer 與 Autoformer 占 90%。pred_len 720 在 6 GiB 上可能 OOM，需要整組改 batch 16，會更久。

## 失敗的 run（T4、T6、T7 填寫）

- T4：Autoformer pred_len 720 全部用 batch 16（seed 2021 的 16 個先在 batch 32 OOM 後重跑；seed 2022、2023 的 32 個直接用 batch 16）。依規則同一組變體一起改（model_id 不含 batch，彙整時要記得這些是 batch 16）。T7 的 36 個、T6 的 24 個也一樣用 batch 16。

## 最新結果（T5 填寫）

**3 個 seed 正式彙整（2026-12-22）**，完整表在 `results_dwt_vs_cnn/summary.md`（T8 才 commit）。配對比較 300 對（5 資料集 × 5 backbone × 4 預測長度 × 3 seed）：

| 比較 | 勝場 | MSE 變化中位數 | Wilcoxon p |
|---|---|---|---|
| norm 對 base | 193/300 | −1.0% | 2e-13 |
| dwt 對 base | 184/300 | −2.3% | 7e-11 |
| cnn 對 base | 178/300 | −1.8% | 1e-9 |
| **dwt 對 norm** | 118/300 | +0.8% | 0.013 |
| **cnn 對 norm** | 94/300 | +0.8% | 5e-5 |
| cnn 對 dwt | 148/300 | +0.0% | 0.87 |

dwt／cnn 對 norm，依 backbone 拆開（各 60 對）：

| backbone | dwt 勝場 | dwt 中位數 | p | cnn 勝場 | cnn 中位數 | p |
|---|---|---|---|---|---|---|
| Autoformer | 40/60 | −1.8% | 0.035 | 36/60 | −1.2% | 0.039 |
| iTransformer | 36/60 | −0.3% | 0.034 | 26/60 | +0.2% | 0.59 |
| Transformer | 25/60 | +2.0% | 0.59 | 22/60 | +3.5% | 0.46 |
| TSMixer | 14/60 | +2.2% | 9e-4 | 9/60 | +2.4% | 5e-6 |
| DLinear | 3/60 | +2.3% | 4e-10 | 1/60 | +0.9% | 2e-11 |

- 對 base 的進步主要來自正規化（norm 勝 193/300）。在 norm 之上加 DWT 或 CNN，整體反而**顯著變差**（dwt p=0.013、cnn p=5e-5），和 seed 2021 單獨看的「沒有差別」不同。
- 只有 Autoformer 加小波／CNN 有小幅但顯著的好處（ILI 的 Autoformer 最明顯：norm 3.640 → dwt 2.837）；iTransformer 的 dwt 好處很小（−0.3%）。DLinear、TSMixer 一致變差。
- DWT 和可學習 CNN 濾波器組沒有差別（p=0.87）。
- 同一設定 3 個 seed 的 MSE 相對標準差中位數 1.4%，和上面 1–3% 的差異同一量級，所以要用配對檢定看。
- Autoformer 在 ETTh1 加 norm／dwt／cnn 都變差 24–33%（base 0.506）。Transformer base 在 ETTh2 發散（3.750），各變體都正常。
- 和 SNaive 比：Exchange 所有訓練的模型都輸 SNaive（相對 1.037 以上），Naive 0.969 最好。
- 頻譜／資料特性與 dwt 增益的 Spearman：高頻能量占比 ρ=−0.60（p=0.29）；水準漂移、尺度變化 ρ=0.90（p=0.037），只有 5 個資料集，不能當結論。
- 成本：DWT／CNN 讓 Transformer、Autoformer、iTransformer 參數加倍、每 epoch 比 base 慢 14–65%；DLinear 參數減半（37k → 19k）。

**T7 消融（2026-12-29，3 個 seed，300 對）**。plain＝不正規化、不轉換、不傳時間特徵（單一分支）；dwt_nonorm＝不正規化的 DWT；cnn_rand＝隨機初始化的 CNN。plain 和 dwt_nonorm 都不傳時間特徵，所以「小波本身」看 dwt_nonorm 對 plain：

| 比較 | 勝場 | MSE 變化中位數 | Wilcoxon p |
|---|---|---|---|
| plain 對 base | 101/300 | +0.0% | 0.82 |
| **dwt_nonorm 對 plain**（只有小波，沒有正規化） | 85/300 | +3.4% | 7e-11 |
| dwt 對 dwt_nonorm（小波之上加正規化） | 214/300 | −5.5% | 2e-21 |
| norm 對 plain | 160/300 | −0.0% | 2e-7 |
| cnn_rand 對 cnn（隨機初始化對 db2 初始化） | 114/300 | +1.2% | 4e-7 |
| cnn_rand 對 norm | 99/300 | +1.9% | 2e-9 |

- 沒有正規化時，小波分解本身讓結果變差：dwt_nonorm 對 plain 在 DLinear、TSMixer、iTransformer 顯著變差（iTransformer 中位數 +18%，Exchange 從 0.352 變成 1.000），Transformer、Autoformer 不顯著。和 P0 的結論一致：進步來自正規化，不是小波。
- 小波之上加正規化很重要（dwt 勝 dwt_nonorm 214/300）。
- 可學習濾波器從 db2 初始化比隨機初始化好（cnn 勝 186/300），隨機初始化的 CNN 學不到比 db2 更好的分解。
- plain 對 base 在 DLinear、TSMixer 完全相同（DLinear 不用時間特徵，TSMixer 自帶 RevIN）；差別只在 Transformer／Autoformer／iTransformer 拿掉時間特徵。

