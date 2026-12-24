# 整體架構

## 用途

說明一個 run 從命令列到結果檔的路徑，以及所有工具共用的命名規則。這個 repo 是 [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)（TSLib）的 fork，專題程式盡量放在新檔案裡，讓上游合併容易。

## 檔案

| 檔案 | 角色 |
|---|---|
| `run.py` | `build_parser()` 定義所有參數（所有模型共用一個扁平的 argparse namespace），依 `--task_name` 選 Exp 類別 |
| `exp/exp_basic.py` | 掃描 `models/*.py` 建立模型表（依檔名延遲載入）、`_acquire_device()` 選裝置 |
| `exp/exp_long_term_forecasting.py` | 長期預測的 train / vali / test 迴圈；寫結果檔與成本檔 |
| `data_provider/data_factory.py` | `--data` → Dataset 類別（`ETTh1`/`ETTm1`/…，或任何有 `date` 欄的 CSV 用 `custom`） |
| `data_provider/data_loader.py` | Dataset 類別：切分、標準化、視窗；`add_cycle_index` 只給 CycleNet/TQNet |
| `scripts/artifacts.py` | `prune()`：刪掉跑完的 run 的 checkpoint 和 `pred/true/q_lo/q_hi.npy` |

## 怎麼運作

```
run.py（解析參數、設 seed）
  └─ Exp_Long_Term_Forecast(args)
       ├─ _build_model()  → models/<--model>.py 的 Model(args)
       ├─ train()  每個 epoch 印 "Epoch: N, Steps: … | Train Loss … Vali Loss … Test Loss …"
       │           早停存 ./checkpoints/<setting>/checkpoint.pth；結束時寫 cost_long_term_forecast.txt 一行
       └─ test()   ./results/<setting>/{pred,true,metrics}.npy、./test_results/<setting>/ 圖
                   在 result_long_term_forecast.txt 附加兩行
```

**新增模型**：在 `models/` 放一個檔案，裡面有 `Model` 類別，`forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` 回傳 `[B, pred_len, c_out]`。模型專用的參數加到 `run.py` 的 parser。額外的訓練 loss 放在模型的 `aux_loss` 屬性（只在 train 模式設定），迴圈會加上去；有 `prob_loss()` 的模型（`models/Prob.py`）用它取代 MSE。

**裝置**：`--use_gpu` 預設開。`_acquire_device()` 只在環境變數 `CUDA_VISIBLE_DEVICES` 沒設時才用 `--gpu` 設定它，所以排程器指定的卡不會被蓋掉。沒有 CUDA 的機器要加 `--no_use_gpu`。

### 結果檔格式

`result_long_term_forecast.txt`（工作目錄下，每個 run 附加）：

```
long_term_forecast_<model_id>_<model>_<data>_ftM_sl96_ll48_pl96_dm512_..._Exp_0  
mse:0.39, mae:0.41, dtw:Not calculated[, crps:…, cov80:…, width80:…]
```

第二行的機率欄位只有 `models/Prob.py` 的 run 才有。`cost_long_term_forecast.txt` 每行：`<setting> params:N epoch_s:S epochs:E peak_mem_mb:M`。

### model_id

`<setting>` 由 model_id、模型、資料和部分超參數組成，但**不含** `--backbone_model`、`--seed`、`--batch_size` 等。所以只差這些的 run 會互相覆蓋，除非 model_id 編進去。專題工具一律用：

```
<資料集>_<seq_len>_<pred_len>_<backbone>_<變體>_s<seed>[_cfg-<標籤>]
```

- 變體：`base`、`plain`、`norm`、`dwt`、`dwt_nonorm`、`cnn`、`cnn_rand`、`graph`（GUI 任意圖）。基準模型用 backbone `Naive`/`SNaive`/`Mean`、變體 `base`、seed 0。
- `_cfg-<標籤>`：設定和實驗矩陣預設不同時才有，各段用 `-` 連接。標籤由 `gui/runs.py:tag()` 產生：`g<雜湊8碼>`（任意圖）、wavelet 名稱、`k<n>`（CNN kernel）、`frz`、`dm<n>`、`el<n>`、`ms`、`ep<n>`、`bs<n>`、`lr<x>`、`pat<n>`、`p<q|g|t>`（機率預測）。`run_matrix.py --prob_head` 也加 `_cfg-p<q|g|t>`。
- 「這個 run 跑過沒」：在結果檔找 `long_term_forecast_<model_id>_` 開頭、且後面**不是** `cfg-` 的行（`gui/runs.py:lookup`、`run_matrix.py:is_done`）。少了這個排除，`X_cfg-pq` 會被當成 `X`。

## 改動時要一起改的地方

- **改 model_id 格式**：`scripts/dwt_vs_cnn/run_matrix.py`（產生、`is_done`）、`gui/runs.py`（`build_runs`、`tag`、`lookup`、`RECORD_RE`）、`scripts/baselines.py:setting`、`scripts/dwt_vs_cnn/collect_results.py:ID_RE`、頁面示範模式的 `mkJob`。
- **新增變體**：`run_matrix.VARIANTS`、`collect_results.ID_RE` 與 `gui/runs.RECORD_RE` 的變體清單、`layers/graph_spec.py:standard`（若有對應的圖）。
- **結果檔第二行加欄位**：`collect_results.METRIC_RE/PROB_RE`、`gui/runs.METRIC_RE/PROB_RE`、`gui/scheduler.py:_parse`。
- **新的命令列參數**：`run.py:build_parser()`。GUI 要能設定的話還要改 `gui/runs.py:normalize`、`build_runs` 和頁面的 `T` 目錄。

## 測試

`tests/test_model_tasks.py`（每個任務頭 forward/backward）、`tests/test_device.py`（`CUDA_VISIBLE_DEVICES` 不被覆寫）、`tests/test_run_matrix.py` 和 `tests/test_gui.py`（命名、標籤與已完成判斷）。

## 已知限制

- `--num_workers` 預設 10；`run_matrix.py` 和 GUI（`gui/runs.py:NUM_WORKERS`）傳 4、`reproduce.py` 傳 0。
- `Dockerfile` 的 `PYTHONPATH` 指向 `/workspace/Time-Series-Library`，但 repo 被複製到 `/workspace`；要在 repo 根目錄執行。
- 舊的 checkpoint（審查修正前的 TSMixer、FEDformer 等）要重新訓練，見 `doc/model_audit.md`。
