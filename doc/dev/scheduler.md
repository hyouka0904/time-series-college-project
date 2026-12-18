# 排程器

## 用途

GUI 的實驗佇列：依 job 順序啟動 run.py，每個執行槽跑一個行程（可以多 GPU、每張卡多個），解析輸出顯示進度和 loss 曲線，重開伺服器後佇列還在。

## 檔案

| 檔案 | 內容 |
|---|---|
| `gui/scheduler.py` | `Scheduler`：job 管理、執行槽、啟動與讀取行程、狀態保存 |
| `gui/runs.py` | `EPOCH_RE`、`ITER_RE`、`SETTING_RE`、`METRIC_RE`、`PROB_RE`（解析 TSLib 的輸出）、`build_runs`、`lookup` |
| `gui/fake_run.py` | 假的 run.py：印出同樣格式的進度，不訓練、不寫結果 |
| `gui_state/jobs.json`、`gui_state/logs/` | 佇列、執行槽設定、每個 run 的 log |
| 頁面 `SCH`/`sched()`/`slotBar()`/`jobAct()` | 排程器分頁 |

## 怎麼運作

- **執行槽**：`gpus` 裡每張卡 `per_gpu` 個；`gpus` 空的時候是 `per_gpu` 個 CPU 行程。預設每張看得到的 GPU 一個。`server.py --gpus 0,1 --per_gpu 2` 或 `POST /api/slots` 修改；縮減執行槽不會中止正在跑的 run。
- **綁卡**：啟動時設 `CUDA_VISIBLE_DEVICES=<卡號>`，run.py 看到的都是 `cuda:0`。`exp_basic._acquire_device` 在這個變數已經設定時不會覆蓋它。
- **迴圈**（`step()`，背景執行緒）：
  - 有空的執行槽，就取下一個「沒暫停的 job 裡、狀態 wait、model_id 沒在跑」的 run（`_next`）。同一個 model_id 不會同時跑兩份，因為它們會寫同一個 checkpoint 資料夾。
  - `_launch` 啟動行程；啟動失敗（OSError）直接標成失敗。
  - `_read` 逐行寫 log 並解析，用 token 確認輸出是這次啟動的行程寫的。
- **加入 job**（`add_job`）：`normalize` → `build_runs`；結果檔裡已經有的 model_id（`lookup`）直接標成完成，不重跑。
- **run 狀態**：`wait` → `run` → `done` / `fail`。失敗時保留最後 20 行輸出。
- **job 操作**：
  - 暫停：中止這個 job 所有正在跑的 run，恢復後從頭重跑，因為 TSLib 沒有中途續訓。
  - 刪除：中止並移除。
  - 重跑失敗：失敗的 run 改回 wait。
  - 移動：調整順序，下一個 run 開始時生效。
- **沒有全域暫停**：原本用 SIGSTOP，只有 POSIX 能用，已經拔掉。
- **伺服器重開**：正在跑的 run 回到 wait。
- **基準 job**（`add_baselines`）：每個資料集一個 `scripts/baselines.py` 行程。

`run_matrix.py --gpus 0 1 --per_gpu N` 在命令列做同樣的事（[experiments.md](experiments.md)）。

## 改動時要一起改的地方

- **TSLib 的輸出格式**：`runs.py` 的正規表示式和 `fake_run.py` 印的內容要一起改，不然測試測不到。
- **run 加欄位**：`add_job` 初始化、`_reset`、`_parse`、頁面的排程表（`detail()`）。
- **jobs.json 格式**：`_load` 要能讀舊檔。

## 測試

`tests/test_gui.py` 的 `SchedulerTest`：
- 依序執行與解析進度。
- 暫停、刪除、重跑與保存。
- 平行槽綁卡、同一 model_id 不重複、平行完成。
- 結果檔已有的 run 不重跑、啟動失敗。

瀏覽器測試：`test_parallel_slots_live`、`test_parallel_slots_demo`。

## 已知限制

- 中止 run 用行程群組送訊號（POSIX）或 terminate（Windows）。
- 多張卡同時跑還沒在多卡機器上實測過，本機只有一張卡。
