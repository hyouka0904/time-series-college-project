# 實驗匯出／匯入

## 用途

把一個實驗（整張圖、訓練設定、資料集資訊、會跑的指令）存成一個 JSON 檔，可以分享、留存、載回 GUI，或不開 GUI 直接照檔案跑。

## 檔案

| 檔案 | 內容 |
|---|---|
| 頁面 `EXP_FORMAT`/`EXP_VERSION`、`exportExp()`、`importExp()` | 標題列「匯出」「匯入」按鈕、`#impFile` |
| `scripts/run_experiment.py` | `load()`、`check_dataset()`、`main()` |

## 怎麼運作

格式 `tsgui-experiment` 第 1 版：

```json
{
  "format": "tsgui-experiment", "version": 1, "saved": "2026-12-18T…",
  "graph": {"nodes": [...], "edges": [...]},
  "cfg": {...},
  "dataset": {"name": "MySales", "channels": 3, "user": true, "rows": 1500, "target": "y", "sha256": "…"},
  "runs": [{"mid": "…", "cmd": "python -u run.py …"}]
}
```

- **匯出**：圖有錯誤時不能匯出。連線模式下 `runs` 由 `POST /api/preview` 產生，所以和排程器實際會跑的指令相同。
- **匯入**：
  - 檢查 format 和版本，檔案上限 5 MB。
  - 只接受認得的節點類型和 `n<數字>` 的 id；不認得的參數丟掉。
  - 每個參數轉成編輯器的型別：數字、選項清單、多選、字串（最多 200 字）。分享來的檔案不可信，不能讓它把 HTML 或錯的型別放進畫布。
  - 連線的兩端必須是存在的節點和埠。
  - 資料集不在這台機器上時，暫時換成第一個資料集並提示；上傳的資料集如果 SHA-256 不同，會提出警告。
- **不開 GUI 執行**：

  ```bash
  python scripts/run_experiment.py exp.tsgui.json --dry_run
  python scripts/run_experiment.py exp.tsgui.json [--no_gpu] [--keep_going] [--keep_artifacts]
  ```

  `cfg` 一律重新經過 `runs.normalize`，所以指令和 model_id 和 GUI 完全一致。結果檔裡已有的 run 會跳過，跑完刪掉 checkpoint 和預測陣列。上傳的資料集必須先在本機上傳同名、同內容的 CSV。

## 改動時要一起改的地方

- **格式變了**：頁面的 `EXP_VERSION` 和 `run_experiment.VERSION` 一起提高；`importExp` 和 `load()` 要能讀舊版本。
- **節點參數型別**：匯入的型別轉換依 `T[type].p[k].t`（`num`/`sel`/`multi`/`txt`），新增型別要在 `importExp` 補上轉換。

## 測試

- `tests/test_gui_browser.py::test_export_import_and_replay`：匯出 → 換範本 → 匯入還原、壞檔被拒、錯誤型別被修正且不會變成 HTML、`run_experiment` 的 model_id 和後端預覽一致。
- `tests/test_gui.py::test_run_experiment_refuses_non_exports`。
