# 測試

## 用途

說明每個測試檔測什麼、要什麼環境、怎麼跑。改功能前先跑相關的測試，commit 前跑全部。

## 怎麼跑

```bash
python -m pytest -q tests                                    # 全部（約 1.5 分鐘；瀏覽器測試需要 playwright）
PW_CHROMIUM=/usr/bin/google-chrome python -m pytest -q tests # 用系統的 Chrome 跑瀏覽器測試
python -m pytest tests/test_multires.py -k cnn               # 一部分
TSLIB_REAL_GUI=1 python -m pytest tests/test_gui_real.py     # 透過 GUI 真的跑 DLinear（要 ETTh1 + GPU）
```

CI（`.github/workflows/gui.yml`）只跑 GUI 和 graph spec 的測試，沒有 linter、沒有模型測試。

## 測試檔

| 檔案 | 需要 | 測什麼 | 對應文件 |
|---|---|---|---|
| `test_multires.py` | torch（CPU） | DWT/CNN 包裝器：五個 backbone 的形狀、奇數長度、MS、重建、backward | [multires.md](multires.md) |
| `test_graph_spec.py` | 純 Python | 圖的驗證、形狀推論、標準圖對應 | [gui-graph.md](gui-graph.md) |
| `test_graph.py` | torch | Graph 模型和 DWT 包裝器一致、各種圖 | [gui-graph.md](gui-graph.md) |
| `test_gui.py` | 純 Python | 設定驗證、model_id 與標籤、結果查詢與配對比較、排程器、上傳、API 防護 | [gui.md](gui.md)、[scheduler.md](scheduler.md)、[datasets.md](datasets.md) |
| `test_gui_browser.py` | playwright + Chromium | 連線與示範模式、形狀檢查與修正、手機版面、導覽、上傳、結果比較、匯出匯入、執行槽、資料特性、機率預測 | [gui.md](gui.md) |
| `test_gui_real.py` | ETTh1 + GPU，`TSLIB_REAL_GUI=1` | 透過 GUI 跑一個真的 DLinear | [gui.md](gui.md) |
| `test_prob.py` | torch | 機率預測頭 | [probabilistic.md](probabilistic.md) |
| `test_collect.py` | pandas、scipy | 結果與成本解析、相對 SNaive、基準模型、清理 | [experiments.md](experiments.md)、[baselines.md](baselines.md) |
| `test_run_matrix.py` | 純 Python | 平行執行綁卡、失敗處理、已完成判斷 | [experiments.md](experiments.md) |
| `test_data_traits.py` | numpy、pandas | ADF、強度、頻譜、上傳資料的特性 | [data-traits.md](data-traits.md) |
| `test_device.py` | torch | `CUDA_VISIBLE_DEVICES` 不被覆寫 | [architecture.md](architecture.md) |
| `test_run_script.py` | 純 Python | 上游 `.sh` 的解析、覆寫、已完成判斷 | [replays.md](replays.md) |
| `test_score_replays.py` | 純 Python | 重跑 log 的解析 | [replays.md](replays.md) |
| `test_paper_models.py` | torch | 上游模型的方程式 | [replays.md](replays.md) |
| `test_model_tasks.py` | torch | 每個任務頭的 forward/backward | [architecture.md](architecture.md) |
| `test_added_models.py` | torch | 移植的模型 | [replays.md](replays.md) |

`tests/graphs.py` 是測試共用的範例圖，不是測試檔。

## 寫測試的約定

- **後端測試不要碰 repo 的真實狀態**：把 `runs.RESULT_FILE` 指到暫存檔，`dataset_table.USER_DIR` 指到暫存資料夾，排程器用暫存的 `state_dir`，並用 `fake=True`。
- **瀏覽器測試**：預設跳過導覽（設定 localStorage），測導覽的才傳 `tour=True`；點了分頁後要等 `aria-selected`，不要假設立即切換。
- **ID 相關的斷言**：測試的 `CFG` 用實驗矩陣的預設值（10 epochs、batch 32、lr 1e-4、patience 3），否則 model_id 會多出 `_cfg-` 標籤。
- **新功能**：至少一個後端測試；使用者看得到的功能加一個瀏覽器測試。
