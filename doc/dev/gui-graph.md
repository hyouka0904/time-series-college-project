# 節點圖與 Graph 模型

## 用途

讓畫布上任意接出來的圖都能訓練，例如每個子頻段用不同 backbone、巢狀分解、加形狀工具。和固定包裝器結構相同的圖，仍用 `--model DWT/CNN/<backbone>` 跑，model_id 和實驗矩陣一致。

## 檔案

| 檔案 | 內容 |
|---|---|
| `layers/graph_spec.py` | 純 Python，不需要 torch：`clean()`（瀏覽器的圖 → spec）、`infer()`/`check()`（形狀推論）、`standard()`（對應到固定包裝器）、`spec_hash()`、`load()` |
| `models/Graph.py` | `--model Graph --graph_spec <檔案>`：每個 spec 節點建一個模組，初始化時做一次假的 forward |
| 頁面 `T` 目錄、`infer()`、`fixes()` | 前端的同一套形狀規則，和「建議轉換」 |
| `gui/runs.py:_from_graph`、`write_spec` | 驗證後寫到 `gui_state/graphs/<sha1>.json` |
| `tests/graphs.py` | 測試用的範例圖 |

## 怎麼運作

1. 頁面送出 `cfg.graph`（節點和連線）。`clean()` 檢查每個節點的參數（`_params`），只留下訓練節點依賴的節點，並給穩定的 id。結果和節點位置無關，所以一樣的圖會得到一樣的 spec 和雜湊。
2. `check()` 對每個預測長度做形狀推論，接不起來就回錯誤訊息給使用者。
3. `standard()` 比對結構簽名：
   - `backbone(dataset)` 對應 base。
   - `denorm(backbone(norm(dataset)))` 對應 norm。
   - `denorm(idwt(backbone(dwt.a(norm(dataset))), backbone(dwt.d(…))))` 對應 dwt。
   - cnn、dwt_nonorm 依此類推。
   
   對應得到就用固定包裝器跑，否則變體是 `graph`、標籤 `g<雜湊8碼>`，用 Graph 模型跑。
4. `models/Graph.py`：
   - backbone 透過 `ResolutionBranch` 建立，各自有通道數、d_model、e_layers。`out='auto'` 時預測「這個尺度上對應 pred_len 的長度」。
   - idwt/icnn 沿用配對的 dwt/cnn 的小波或濾波器。
   - denorm 用上游最近一個還沒關閉的 norm，只還原 chsel 留下的通道。

### 形狀

`('TC', (T, C))`、`('CT', (C, T))` 或 `('CNL', (C, N, Lp))`，不含 batch。每個形狀還帶：
- `chain`：時間軸經過的子頻段轉換，讓 `out='auto'` 和 idwt/icnn 知道對應關係。
- `norms`：還沒關閉的 norm，讓 denorm 知道用誰的統計量、哪些通道還在。

長度公式：DWT `(n + k - 1) // 2`，IDWT `2m - k + 2`，CNN `ceil(n / 2)`（k 是小波濾波器長度：haar 2、db2 4、db4/sym4 8）。

### 節點類型

資料：`dataset`；前處理：`norm`、`dwt`、`cnn`；`backbone`；重建：`idwt`、`icnn`、`denorm`；形狀工具：`transpose`、`crop`、`tproj`、`chsel`、`patch`、`flathead`；`trainer`。顯示用節點（`results`、`forecast`、`wavview`）不會進 spec。

## 改動時要一起改的地方

- **形狀規則有兩份**：`layers/graph_spec.py` 和頁面的 `T`。兩邊都要改，`tests/test_gui_browser.py::test_page_and_server_agree_on_shapes` 會比對。
- **新增節點類型**：`graph_spec.NAMES/INS/OUTS/_params/infer`、`models/Graph.py` 的模組建立、頁面 `T`（含屬性面板、調色盤分類）。
- **spec 格式改變**：提高 `SPEC_VERSION`；已經存在 `gui_state/graphs/` 的舊檔案會被 `load()` 拒絕。
- **新的標準結構**：`standard()` 和 `run_matrix.VARIANTS`。

## 測試

`python -m pytest tests/test_graph_spec.py tests/test_graph.py`：
- `test_graph_spec.py` 不需要 torch：標準圖的對應、形狀、巢狀轉換、錯誤訊息、存讀往返。
- `test_graph.py`：Graph 在標準圖上和 `models/DWT.py` 完全一致、每頻段不同 backbone、CNN 與巢狀、形狀工具、denorm 跟著通道選擇。

## 已知限制

- Graph 模型不傳時間特徵（和包裝器相同）。
- 多層分解要串接多個 DWT 節點；DWT 節點本身只做一層。
