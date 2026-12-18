# 基準模型（Naive / SNaive / Mean）

## 用途

不用訓練的基準，在和 run.py **完全相同**的測試視窗與標準化上算分，作為相對指標的分母：一個模型的 MSE 除以 SNaive 的 MSE，小於 1 才算贏過「重複上一個週期」。做法參考 darts 和 GIFT-Eval。

## 檔案

| 檔案 | 內容 |
|---|---|
| `scripts/baselines.py` | `predict()` 三種方法、`test_data()` 用 TSLib 的 Dataset 取測試集、`score()` 分塊計算、`setting()` 產生結果檔的 setting 名稱 |
| `scripts/dwt_vs_cnn/collect_results.py` | `add_relative()`、`geomean()` |
| `gui/runs.py` | `baseline_runs()`、`compare(a, 'SNaive')` |
| `gui/scheduler.py` | `add_baselines()`：GUI 的「計算基準」排成一個 job |

## 怎麼運作

```bash
python scripts/baselines.py                       # 每個檔案存在的資料集，用它的標準預測長度
python scripts/baselines.py --datasets ETTh1 ILI --force
```

- **Naive** 重複最後一個值；**SNaive** 重複最後一個週期，週期來自 `dataset_table.BUILTIN_PERIODS` 或上傳時推斷的值，週期比 seq_len 長時（Weather 144 > 96、ILI 52 > 36）退回 Naive；**Mean** 用輸入視窗的平均。
- 結果以 model_id `<資料集>_<seq_len>_<pred_len>_<方法>_base_s0` 附加到 `result_long_term_forecast.txt`，所以其他工具都把它們當成一般的 run 讀。
- 已經在結果檔裡的組合會跳過，`--force` 重算。檔案不存在的資料集跳過並提示。
- `score()` 每次最多處理約 2,000 萬個值，ECL、Traffic 在 720 步時也不會吃光記憶體。
- GUI「結果比較」的「相對 SNaive」檢視透過 `GET /api/compare?a=<變體>&b=SNaive`，只平均和 SNaive 配對成功（同資料集、seq_len、pred_len）的 run。

## 改動時要一起改的地方

- **新增方法**：`baselines.METHODS` 和 `predict()`、`collect_results.BASELINES`、`gui/runs.BASELINE_BBS`、頁面結果比較的 `BL`。
- **週期規則**：`dataset_table.BUILTIN_PERIODS` 和 `infer_freq()`；`data_traits.py` 用同一個週期做季節分解。

## 測試

`tests/test_collect.py`：`test_baseline_predictions`、`test_baselines_skip_missing_files`、`test_baseline_chunks_do_not_change_scores`、`test_relative_to_seasonal_naive`（只和同 seq_len 的 SNaive 配對）；`tests/test_gui.py::test_baseline_job`；`tests/test_gui_browser.py::test_results_relative_to_seasonal_naive`。

## 已知限制

- SNaive 只用一個週期；有多重季節性的資料（每日加每週）只用到最短的週期。
