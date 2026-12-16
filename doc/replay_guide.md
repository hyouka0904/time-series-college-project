# 本機論文評測與重跑

[本機評分表](reproduction.md) · [每次執行的參數](scores.csv) · [模型對照](model_audit.md)

範圍是 [Time-Series-Library 上游排行榜](https://github.com/thuml/Time-Series-Library) 六欄的可執行子集，另加各模型實驗。每個數字都是本機單次執行，沒有對不同資料集或任務合併排名。沒有重跑專題 DWT/CNN 矩陣。

## 執行環境

本次使用 Linux、Python 3.11、GTX 1660 Ti 6 GiB，主環境沿用主機的 PyTorch 2.11.0+cu128。執行前先用正確的 CUDA 環境確認 `torch.cuda.is_available()`。預測時間長度以步為單位。未明列的種子用 2021，TSMixer 依作者設定用 0。

在儲存庫根目錄執行。已有安裝 PyTorch 的環境時，可沿用本次做法。

```bash
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-tsfm.txt pytest playwright
python -m pip check
python -m venv .venv/moirai
.venv/moirai/bin/python -m pip install -r requirements-moirai.txt
.venv/moirai/bin/python -m pip check
python scripts/fetch_replay.py --weights
python scripts/fetch_replay.py --weights --verify-only
```

核心評測不需要預訓練模型。省略 `--weights` 可只準備資料。資料來源是 [ETDataset](https://github.com/zhouhaoyi/ETDataset) 與 [TSLib 資料庫](https://huggingface.co/datasets/thuml/Time-Series-Library)。[資料清單](../scripts/replay_data.json) 及 [權重清單](../scripts/weights.json) 記錄 SHA-256。程式不會覆寫雜湊不符的既有檔案。

Moirai 的 uni2ts 2.0.0 需要較早的 PyTorch 與 NumPy。Sundial、TimeMoE 的生成介面使用 Transformers 4.40.1。三者在 `.venv/moirai` 執行。後兩個會載入作者提供的 Python 程式，請只執行已審查的固定版本。零樣本腳本會再次確認雜湊並關閉 Hugging Face 線上下載。Mamba 缺少原生擴充時採用逐步計算，長序列會較慢。

## 依序重跑

```bash
python scripts/paper_forecasts.py --models DLinear iTransformer TSMixer SegRNN FreTS TimeFilter
python scripts/reproduce.py
python scripts/lookback_search.py
python scripts/replay_forecasts.py --resume
python scripts/zero_shot_replay.py
python scripts/score_replays.py
```

每條指令會重建對應紀錄。先前執行過相同設定時，訓練程序會重寫其 checkpoint。附加預測腳本的 `--resume` 會跳過已有最終分數的模型，修改設定後請移除該參數並指定 `--models`。所有訓練均由各自的 `run.py` 程序執行，資料載入工人數設為 0。模型名稱、重跑參數與指標保存在 CSV。評分整理只接受測試結束後的數字，忽略中間的 Test Loss 和失敗紀錄。

- **論文設定**採 [DLinear 原作者腳本](https://github.com/cure-lab/LTSF-Linear/blob/main/scripts/EXP-LongForecasting/Linear/etth1.sh)、[iTransformer ETTh1](https://github.com/thuml/iTransformer/blob/main/scripts/multivariate_forecasting/ETT/iTransformer_ETTh1.sh)、[Google TSMixer](https://github.com/google-research/google-research/blob/master/tsmixer/tsmixer_basic/run_tuned_hparam.sh)、[SegRNN 表 4](https://arxiv.org/pdf/2308.11200)、[FreTS 表 2](https://arxiv.org/pdf/2311.06184) 和 [TimeFilter 表 6](https://arxiv.org/pdf/2501.13041)。使用本專案 PyTorch 實作。TSMixer 的 BatchNorm 若最後一批只有一例，採用執行期統計量。FreTS 只以訓練資料擬合 min-max，未複製作者的完整參數搜尋。TimeFilter 的輔助損失權重參考[原始訓練程式](https://github.com/TROUBADOUR000/TimeFilter/blob/main/exp/exp_long_term_forecasting.py)。
- **回看視窗搜尋**固定預測長度 96。按每個模型最低驗證 MSE 選 96 或 336，取該次最佳驗證 checkpoint 的測試分數。DLinear 336 與 TimeMixer 96 沿用已執行的候選，PatchTST 兩次採[作者的訓練參數](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/scripts/PatchTST/etth1.sh)。這組 PatchTST 與固定 96 欄採不同參數。不同作者的回看搜尋範圍未全部重現。
- **附加預測**先取上游 ETTh1 腳本第一組設定。FreTS、TimeFilter、MSGNet、SCINet、TemporalFusionTransformer 缺少相應腳本，改用 96→96、模型寬度 64、前饋寬度 128、4 heads。遇 CUDA OOM 會逐次將 batch 減半，保留失敗紀錄。Mamba 兩種實作皆限制輸入長度至少等於預測長度。
- **M4**使用 Weekly 359 條序列，從每條訓練序列尾部留出 13 步選最佳 epoch。最終使用完整訓練歷史預測官方測試區間。單一頻率只列 sMAPE，未計算六頻率 OWA。
- **填補**採上游 ETTh1 隨機遮罩率 0.125。只計算被遮罩點。各模型的隨機數消耗不同，不能假設遮罩完全一樣。
- **分類**從 TRAIN 分層切出 20% 驗證，按子訓練集標準化。驗證準確率用於早停。原始程式選用 TEST 的早期試跑不進評分表。MambaSL 改為從頭訓練。Nonstationary Transformer 沿用 TimesNet 的分類參數。
- **MSL**先按時間切為訓練和驗證，標準化只擬合前 80%。同時列出上游調整後與未調整的驗證閾值 F1。KAN-AD 視窗 64、其他模型 100，滑動視窗中的時點會重複計入。原始 F1 和調整後 F1 不可互換。
- **預訓練模型**用 ETTh1 油溫，回看 512、預測 96，共 2,785 個視窗。這是相同條件的權重測試，無法證明訓練語料排除了 ETTh1。Chronos-Bolt、Moirai 2.0、TimesFM 2.5 與上游所連結的初版論文有版本差異。

## GUI 與測試

```bash
PW_CHROMIUM=/usr/bin/google-chrome TSLIB_REAL_GUI=1 OMP_NUM_THREADS=2 python -m pytest -q tests
python gui/server.py --open
```

若未安裝 Chrome，先執行 `python -m playwright install chromium` 並省略 `PW_CHROMIUM`。瀏覽器測試使用模擬訓練，檢查連線、預覽、排程、loss、錯誤修正、Graph、離線展示和窄螢幕。真實測試使用獨立暫存目錄，經由本機 HTTP 執行 DLinear 一個 epoch，檢查暫停佇列、日誌、預測、真值與摘要。另一次實機測試確認 Linux 在全域暫停時顯示 T (stopped)，恢復後完成。沒有驗證 Windows 或實體手機。

## 本次驗收

在 GTX 1660 Ti 和 Chrome 環境下，含真實 GUI 訓練的完整測試共 163 項通過。55 組實驗覆蓋 41 個上游模型。44 組 MSE／MAE 均與各自的 metrics.npy 一致，其中 41 組預測另以 pred.npy 和 true.npy 重新計算。其餘 3 組填補只評遮罩位置。分類、短期預測及異常偵測另外使用各任務日誌。

WPMixer 依附錄分開設定嵌入 dropout 0.1 與 mixer dropout 0.4。原批次 256 超出顯存，最後採 64。ETSformer 修正 GPU 頻率索引後單獨重跑成功。結果表保留單次測量，尚未估計跨種子的變異。
