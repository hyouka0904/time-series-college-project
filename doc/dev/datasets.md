# 資料集表與 CSV 上傳

## 用途

所有工具（GUI、基準、資料特性、匯出）都從同一份資料集清單取資料：內建資料集，加上使用者在 GUI 上傳到 `dataset/user/` 的 CSV。

## 檔案

| 檔案 | 內容 |
|---|---|
| `scripts/dataset_table.py` | `spec(name)`、`table()`、`path(name)`、`user()`、`add()`、`remove()`、`infer_freq()`、`default_pred_lens()` |
| `dataset/user/index.json` | 上傳的資料集索引；`_removed` 記錄刪掉的名稱和它的 SHA-256 |
| `gui/server.py` | `POST /api/datasets`（上傳）、`POST /api/datasets/<name>/delete` |
| 頁面 `dsPanel`/`upload`/`delUser` | 資料集節點屬性面板裡的上傳區 |
| `scripts/fetch_replay.py`、`scripts/replay_data.json` | 下載內建資料集並驗證 SHA-256 |

**不要在 `scripts/` 底下建 `datasets.py`**：它會蓋過 HuggingFace 的 `datasets` 套件，而 `data_loader.py` 會 import 那個套件。

## 怎麼運作

- **內建**：`run_matrix.DATASETS` 的 9 個（ETTh1/h2/m1/m2、Exchange、Weather、ILI、ECL、Traffic），週期在 `BUILTIN_PERIODS`。
- **上傳的檢查**（`add()`）：
  - 名稱：英文字母開頭的英數字，最多 32 字，因為會進 model_id。不能和內建名稱相同。
  - 第一欄要叫 `date`、能解析、嚴格遞增、沒有空值。
  - 其他欄都要是數值、沒有空值。非數值欄直接拒絕，不會偷偷丟掉。
  - 上限 200 萬列、2000 欄，請求本身上限 256 MB。
  - 開頭的 BOM（Excel 會寫）會先去掉。
- **自動推斷**：
  - 取樣間隔的中位數決定 TSLib 的 `--freq` 和季節週期：一天以內用一天，日資料用 7，週資料用 52，月資料用 12。
  - seq_len：訓練段夠長就用 96。
  - 預測長度：從 96/192/336/720 裡挑放得下的；都放不下就從 6–60 挑。
  - 目標欄預設最後一欄。
- **執行方式**：上傳的資料集用 `--data custom --root_path <絕對路徑> --target=<欄名> --freq <碼>` 跑，切分方式和 TSLib 的 custom 相同（70/10/20）。`--target=` 寫成一個 token，因為欄名可能以 `-` 開頭。
- **同名保護**：結果是用 model_id（只含名稱）對應的，所以同名但內容不同的檔案會被拒絕。刪掉的名稱也會留下雜湊，之後只能再上傳同一份檔案。
- **並行**：GUI 伺服器是多執行緒，`index.json` 的讀改寫由 `_LOCK` 保護。檔案先寫到暫存檔再 `os.replace`。

## 改動時要一起改的地方

- **新增內建資料集**：見 [experiments.md](experiments.md#改動時要一起改的地方)。
- **index.json 加欄位**：`add()` 寫入、`spec()` 讀出、`gui/runs.py:meta()` 傳給頁面。
- **上傳限制**：`MAX_ROWS`/`MAX_COLS`、`gui/server.py:MAX_UPLOAD`、頁面 `upload()` 的 256 MB 檢查。

## 測試

`tests/test_gui.py` 的 `test_upload_and_run`、`test_upload_rejects`（含同名保護）、`test_short_data_horizons_sorted`、`test_frequency_inference`、`test_bom_odd_target_and_concurrent_uploads`（BOM、`-x` 目標欄、8 個執行緒同時上傳），以及 `tests/test_gui_browser.py::test_upload_own_csv`。測試會把 `dataset_table.USER_DIR` 指到暫存資料夾。

## 已知限制

- 頻率推斷只看取樣間隔的中位數；不規則取樣的資料可能推斷錯。
- 上傳的 CSV 會整份讀進記憶體（pandas）。
