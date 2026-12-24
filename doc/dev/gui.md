# GUI 總覽

## 用途

用節點拼出預測模型，自動檢查張量形狀，排進佇列訓練，再看結果、小波子頻段、預測曲線和資料特性。頁面可以單獨開（示範模式，資料是模擬的），也可以由本機伺服器提供（連線模式，會真的跑 run.py）。

## 檔案

| 檔案 | 內容 |
|---|---|
| `gui/static/index.html` | 整個前端，一個自含的檔案（HTML + CSS + JS，沒有建置步驟） |
| `gui/server.py` | `ThreadingHTTPServer`：提供頁面和 `/api/*`；`serve()` 給測試用 |
| `gui/runs.py` | 不 import torch：設定驗證（`normalize`）、指令產生（`build_runs`、`tag`；每個 run 帶 `--num_workers` `NUM_WORKERS`=4，和 `run_matrix.py` 一樣，不進 model_id）、結果查詢（`finished`、`lookup`、`summary`、`compare`、`forecast`）、資料特性與取樣 |
| `gui/scheduler.py` | 排程器，見 [scheduler.md](scheduler.md) |
| `gui/fake_run.py` | `--fake` 模式和測試用的假 run.py |
| `layers/graph_spec.py`、`models/Graph.py` | 節點圖，見 [gui-graph.md](gui-graph.md) |

```bash
python gui/server.py --open                     # http://127.0.0.1:8765
python gui/server.py --fake                     # 模擬 run，不用 GPU 和資料
python gui/server.py --gpus 0,1 --per_gpu 2     # 執行槽
```

## 怎麼運作

### 頁面結構（`index.html` 裡依序的區段，搜尋 `// ----------` 可以跳）

| 區段 | 重點 |
|---|---|
| shapes / component catalogue | `DS`、`PL`、`SEQ`（資料集表，連線時由 `/api/meta` 取代）、`T`（每種節點的參數 `p`、輸入輸出、形狀函式 `f`、屬性面板 `ui`） |
| state / palette / shape inference / graph analysis | `S`（節點、連線、選取、縮放）、`build(k)` 範本、`infer()` 形狀推論、`analyse()` 產生要送後端的 `cfg` |
| render / inspector / popover | 畫節點和連線、屬性面板、形狀不符時的「建議轉換」 |
| command generation | 示範模式的命令預覽；連線模式改用 `POST /api/preview` |
| dock tabs | `TABS`：產生的指令、排程器、結果比較、小波視覺化、預測檢視、資料特性 |
| backend | `api()`、`LIVE`；`setMeta()` 套用伺服器的資料集表 |
| own datasets | 上傳與刪除 CSV（[datasets.md](datasets.md)） |
| scheduler | `SCH`、`poll()`（連線時每秒 `/api/state`）、示範模式的模擬 run、`slotBar()` |
| results | `heat()` 熱圖、`res()`；示範資料 `R` 來自 114 上報告（修正前的程式、單一 seed） |
| traits / wavelet view / forecast view | 資料特性表、真正的一層 DWT（`dwt1`/`idwt1`）、預測和真值（含機率區間帶） |
| export / import | [export-import.md](export-import.md) |
| tour | [tour.md](tour.md) |
| start / hooks for tests | 啟動流程；`window.TSGUI` 給瀏覽器測試用 |

### API（`gui/server.py`）

| 方法與路徑 | 用途 |
|---|---|
| `GET /api/meta` | 資料集（含上傳的）、backbone、變體、wavelet；`live`、`fake`、`no_gpu` |
| `GET /api/state` | 所有 job 和 run 的狀態、執行槽 |
| `GET /api/summary` | 結果檔裡每個 run 的 MSE/MAE（舊的結果比較用） |
| `GET /api/compare?a=<變體>&b=<變體或 SNaive>` | 只平均配對成功的 run（[baselines.md](baselines.md)） |
| `GET /api/log?job=&run=` | run 的最後 200 行 log |
| `GET /api/forecast?job=&run=&i=&c=` | 第 i 個測試樣本、第 c 個通道的預測、真值與區間 |
| `GET /api/traits?ds=` | 資料特性（快取） |
| `GET /api/sample?ds=&col=&start=&n=` | 資料集某一欄的一段（小波視覺化用） |
| `POST /api/datasets` | 上傳 CSV `{name, csv, target?, seq_len?}` |
| `POST /api/datasets/<name>/delete` | 刪除上傳的資料集 |
| `POST /api/baselines` | `{datasets: [...]}` 排入基準計算 |
| `POST /api/slots` | `{gpus: [...], per_gpu}` |
| `POST /api/preview` | `{cfg}` → 每個 run 的 model_id 和指令 |
| `POST /api/jobs` | `{name, graph, cfg}` 加入排程 |
| `POST /api/jobs/<id>/<pause|resume|delete|retry|move>` | job 操作；move 帶 `{to}` |

錯誤回應：設定錯誤、型別錯誤、非物件 JSON 回 400；找不到回 404；其他例外回 500 並附訊息。

### 安全規則（伺服器會啟動行程）

- 預設只綁 `127.0.0.1`；Host 標頭必須是本機名稱（防 DNS rebinding）。`--host` 改成區網 IP 時沒有任何驗證，任何人都能排程，所以不要這樣做。
- POST 只收 `Content-Type: application/json`，跨站表單送不進來；一般請求上限 1 MB，上傳 256 MB。
- 瀏覽器送來的值一律經過 `runs.normalize` / `graph_spec.clean` 驗證才進命令列；任意圖的 spec 寫成 `gui_state/graphs/<sha1>.json`，命令列只帶路徑。
- 頁面裡插進 HTML 的字串要經過 `esc()`；toast 用 `textContent`。匯入的檔案會先把參數轉成正確型別。

## 改動時要一起改的地方

- **新增節點參數**：頁面 `T[type].p`、`layers/graph_spec.py:_params`；會影響指令的話還有 `gui/runs.py:normalize/build_runs/tag`。
- **新增分頁**：`TABS`、`tab()`、`<div class="pane" id="p-…">`；導覽的「看結果」步驟文字。
- **新增 API**：`server.py` 的 `do_GET`/`do_POST`、本文件的 API 表、`tests/test_gui.py`。
- **改訓練節點預設值**：要和 `gui/runs.TRAIN_DEFAULTS` 及 `run_matrix.py` 一致，否則預設設定也會被加上 `_cfg-` 標籤。

## 測試

```bash
python -m pytest tests/test_gui.py                                  # 後端，不需要瀏覽器
PW_CHROMIUM=/usr/bin/google-chrome python -m pytest tests/test_gui_browser.py   # playwright
TSLIB_REAL_GUI=1 python -m pytest tests/test_gui_real.py            # 透過 GUI 真的跑 DLinear（要 ETTh1 + GPU）
```

瀏覽器測試會設定 localStorage 跳過導覽，並把 `runs.RESULT_FILE`、`dataset_table.USER_DIR` 指到暫存位置，避免讀到 repo 的真實結果。CI（`.github/workflows/gui.yml`）只跑 GUI 和 graph spec 的測試。

## 已知限制

- 頁面是一個近千行的檔案，沒有模組化；改之前先用上表找到區段。
- 示範模式的結果比較用的是 114 上報告的舊數字，只用來展示介面。
