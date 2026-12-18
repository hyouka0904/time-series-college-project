# 上游模型與論文重跑

## 用途

確認上游 TSLib 的模型和論文一致（架構、正規化、預設超參數），並在本機重跑論文設定比較分數。這部分和專題的 DWT/CNN 矩陣分開，結果不能混用。

## 檔案

| 檔案 | 內容 |
|---|---|
| `doc/model_audit.md` | 每個模型和論文的對照、修過的 bug（第一、四節）、移植的新模型（第五節） |
| `doc/replay_guide.md` | 怎麼重跑（環境、下載、依序執行） |
| `doc/reproduction.md`、`doc/scores.csv` | 本機分數和論文差距，由 `score_replays.py` 產生 |
| `doc/paper_checks.md` | 額外的論文對照，由 `paper_checks.py --summary` 產生 |
| `scripts/fetch_replay.py`、`replay_data.json`、`weights.json` | 下載資料與權重，用 SHA-256 驗證 |
| `scripts/reproduce.py` | 每個上游任務一個基準，log 在 `results/replay` |
| `scripts/score_replays.py` | `results/` → `doc/reproduction.md`、`doc/scores.csv` |
| `scripts/paper_checks.py` | 專題 backbone、FEDformer-f/-w、PatchTST/WPMixer 的論文設定、新移植的模型；log 在 `results/paper_checks/<case>.log` |
| `scripts/run_script.py` | 不用改上游的 `.sh` 就能列出、篩選、覆寫參數執行 |
| `scripts/replay_forecasts.py`、`paper_forecasts.py`、`zero_shot_replay.py`、`lookback_search.py` | 其他重跑工具 |

## 怎麼運作

```bash
python scripts/fetch_replay.py [--weights] [--verify-only]
python scripts/reproduce.py --only <任務|模型>
python scripts/score_replays.py
python scripts/paper_checks.py [--cases <前綴> ...] [--summary]
python scripts/run_script.py scripts/long_term_forecast/ETT_script --list
python scripts/run_script.py scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh --pred_len 96 --set train_epochs=1 --dry_run
```

- `paper_checks.py`：log 裡已經有最終分數的 case 會跳過；跑完刪 checkpoint 和預測陣列（`--keep_artifacts` 保留）。
- 從作者程式移植的模型（CycleNet、TQNet、SparseTSF、FITS、TimeBase、SOFTS、xPatch、TimeKAN、TimeBridge、DUET）：
  - CycleNet/TQNet 需要 `--cycle`，`data_loader.add_cycle_index` 只替這兩個模型多加一欄週期位置。
  - 額外的 loss 放在 `aux_loss`。
  - FITS 回傳 `seq_len + pred_len` 步，迴圈只取最後 `pred_len`。
- 照論文的預設值，但都有關閉旗標：PatchTST `--patchtst_paper`、WPMixer `--wp_revin`、TSMixer `--use_norm`；FEDformer 的小波版本要 `--fed_version Wavelets`。
- Moirai、Sundial、TimeMoE 需要舊版套件，在 `.venv/moirai` 裡跑（`requirements-moirai.txt`）。

## 改動時要一起改的地方

- **修了某個模型**：在 `doc/model_audit.md` 記錄；如果影響舊分數，在 `doc/reproduction.md` 註明，並重跑該模型。
- **新增論文對照**：`paper_checks.py` 的 case 表（論文數字、指令），再跑 `--summary`。
- **新增資料或權重**：`replay_data.json` / `weights.json` 的 SHA-256。

## 測試

`tests/test_paper_models.py`（模型方程式）、`tests/test_model_tasks.py`（每個任務頭）、`tests/test_added_models.py`（移植的模型、週期索引和作者的 loader 一致）、`tests/test_score_replays.py`、`tests/test_run_script.py`。

## 已知限制

- 本機 6 GiB 的卡跑不了某些論文設定：WPMixer 從 batch 256 降到 64；Autoformer 在 720 用 batch 32 放不下；FEDformer-w 在卡上有其他東西時也會 OOM。
- DUET 的論文數字是 TFB 協定，不放進對照。
