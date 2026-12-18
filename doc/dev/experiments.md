# 實驗矩陣與彙整

## 用途

批次跑「資料集 × backbone × 變體 × 預測長度 × seed」，再彙整成論文用的表格：平均±標準差、配對勝場與 Wilcoxon 檢定、相對 SNaive 的分數、成本，以及增益和資料特性的相關。

## 檔案

| 檔案 | 內容 |
|---|---|
| `scripts/dwt_vs_cnn/run_matrix.py` | 產生並執行 run.py 指令；`DATASETS`、`BACKBONES`、`VARIANTS`、`PRESETS` 都在這裡 |
| `scripts/dwt_vs_cnn/collect_results.py` | 讀結果檔和成本檔 → `results_dwt_vs_cnn/` |
| `scripts/dwt_vs_cnn/spectral_stats.py` | 各資料集的細節頻段能量占比、頻譜平坦度、lag-1 自相關 → `spectral.csv` |
| `scripts/artifacts.py` | 跑完刪 checkpoint 和預測陣列 |

## 怎麼運作

### run_matrix.py

```bash
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --dry_run          # 列出要跑的 run
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going
python scripts/dwt_vs_cnn/run_matrix.py --datasets ETTh1 --pred_lens 96 --seeds 2021 --variants base dwt
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --gpus 0 1 --per_gpu 2   # 同時 4 個，log 在 logs/run_matrix/
python scripts/dwt_vs_cnn/run_matrix.py ... --prob_head quantile             # 機率預測，model_id 加 _cfg-pq
```

- **預設集**：`p0`（ETTh1、ETTh2、Exchange、Weather、ILI × 5 個 backbone × base/norm/dwt/cnn × 3 seed）、`p1`（ETTm1、ETTm2）、`p1_ablation`（plain、dwt_nonorm、cnn_rand）。`--preset` 會**覆蓋**命令列給的 `--datasets`/`--seeds` 等。
- **續跑**：結果檔裡已經有的 model_id 會跳過（`is_done`），所以同一個指令重跑就是補跑失敗的。帶 `_cfg-` 的 run 不算數。
- **平行**：`--gpus` 加 `--per_gpu` 時用 thread pool 加裝置佇列，每個 run 用 `CUDA_VISIBLE_DEVICES` 綁卡，各自寫 log 到 `--log_dir`。
- **清理**：跑完成功的 run 會刪 `checkpoints/<setting>/` 和 `results/<setting>/` 裡的 `pred/true/q_lo/q_hi.npy`；`--keep_artifacts` 保留。
- **超參數**：batch 32、epoch 10、patience 3、lr 1e-4、num_workers 4；ILI 用 seq 36、label 18、預測長度 24/36/48/60。`--batch_size` 等**不會**進 model_id。HANDOFF 的規則是：要改就整組變體一起改，並記錄在 HANDOFF（例如 Autoformer 720 OOM 時整組改 batch 16）。

### collect_results.py

```bash
python scripts/dwt_vs_cnn/collect_results.py [--result_file …] [--cost_file …] [--out results_dwt_vs_cnn]
```

輸出到 `--out`：

| 檔案 | 內容 |
|---|---|
| `runs.csv` | 每個 run 一列：資料集、seq_len、pred_len、backbone、變體、seed、mse、mae、成本、`rel_mse`/`rel_mae` |
| `summary.csv` | 每格（資料集×backbone×變體×pred_len）的平均、標準差、seed 數 |
| `summary.md` | 各資料集 MSE 表（四個預測長度平均）、對 base 和對 norm 的配對勝場與 Wilcoxon p 值、相對 SNaive 的幾何平均、機率預測表、成本中位數、增益和高頻占比的 Spearman ρ、增益和資料特性的相關 |

- 解析 model_id 用 `ID_RE`；帶 `_cfg-<標籤>` 的 run 會變成變體 `<變體>+<標籤>`，不會混進主表。
- 去重的鍵是 `KEY = 資料集, seq_len, pred_len, backbone, 變體, seed`，同一個鍵出現多次時保留最後一次。
- 相對分數（`add_relative`）除以同資料集、seq_len、pred_len 的 SNaive。
- 頻譜和特性的相關分析需要先跑 `spectral_stats.py`、`data_traits.py`，產生 `spectral.csv`、`traits.csv`。

## 改動時要一起改的地方

- **新增資料集**：`run_matrix.DATASETS`（同時是 `scripts/dataset_table.py` 的內建清單）、`dataset_table.BUILTIN_PERIODS`（SNaive 的週期）、頁面的 `DS`/`PL`/`SEQ`（示範模式用），以及 `scripts/replay_data.json`（下載與雜湊）。
- **新增變體**：`VARIANTS`、`collect_results.ID_RE`、`gui/runs.RECORD_RE`；GUI 要能選的話還有 `layers/graph_spec.standard`。
- **新的彙整表**：只改 `collect_results.main`；`tests/test_collect.py` 用合成的結果檔測試。

## 測試

`tests/test_run_matrix.py`（平行執行時的裝置分配、失敗後是否繼續、`is_done` 排除帶標籤的 run）、`tests/test_collect.py`（解析結果與成本、相對分數）、`tests/test_gui.py::test_runs_match_run_matrix`（GUI 和矩陣產生相同的 model_id）。

## 已知限制

- `--batch_size` 不在 model_id 裡，batch 16 和 batch 32 的 run 會被當成同一個；要靠 HANDOFF 的紀錄區分。
- Wilcoxon 至少要 6 對才算 p 值，否則顯示 nan。
