# DWT / CNN 包裝器

## 用途

專題的研究問題是：在預測模型（backbone）前面先做 DWT 分解，對不同 backbone 有沒有幫助？這些改善有多少其實只是 instance normalisation 的功勞？這兩個包裝器把任何支援的 backbone 包起來，分別用固定的小波和可學習的濾波器做分解。

## 檔案

| 檔案 | 內容 |
|---|---|
| `models/DWT.py` | `Model`：instance norm → `DWTCore`（DWT → 每個子頻段一個 backbone → IDWT）→ 反正規化 |
| `models/CNN.py` | 同樣的結構，DWT 換成 `LearnableFilterBank`：分析用 stride 2 的 `Conv1d(1→2)`，合成用 `ConvTranspose1d`，濾波器所有通道共用 |
| `layers/DWT_Decomposition.py` | 從 WPMixer 拿來的 DWT/IDWT（pytorch_wavelets 實作），也算子頻段長度 `input_w_dim`/`pred_w_dim` |
| `layers/MultiRes_Branch.py` | 共用元件：`ResolutionBranch`、`InstanceNorm`、backbone 白名單 `SUPPORTED_BACKBONES`、`load_backbone` |

## 怎麼運作

```
x [B, L, C] ─norm─▶ DWT ─▶ cA [B, C, L_a] ─backbone─▶ ŷA ┐
                       └▶ cD [B, C, L_d] ─backbone─▶ ŷD ┴─IDWT─▶ 取最後 pred_len ─denorm─▶ [B, pred_len, c_out]
```

- `ResolutionBranch` 複製 args，把 `seq_len`/`pred_len` 改成子頻段長度，把 `label_len` 截到不超過子頻段長度，自己建 decoder 輸入，並且**不傳時間特徵**（下採樣後的子頻段對不上時間戳）。
- `InstanceNorm` 是沒有仿射參數的 RevIN；`denorm(y, c_out)` 用最後 `c_out` 個通道的統計量，所以 `--features MS` 時只用目標欄。
- CNN 用 `--cnn_init db2` 從 db2 濾波器開始（等於從 DWT 出發），`--cnn_freeze 1` 固定濾波器（理論上應該和 DWT 表現相同，當作健全性檢查）。

### 旗標

| 旗標 | 預設 | 作用 |
|---|---|---|
| `--backbone_model` | DLinear | 每個分支用的 backbone，必須在 `SUPPORTED_BACKBONES` 裡 |
| `--wavelet` | db2 | pywt 的小波名稱（GUI 限 haar/db2/db4/sym4） |
| `--dwt_level` | 1 | 分解層數（GUI 和實驗矩陣只用 1） |
| `--dwt_no_decomp 1` | 0 | 不做轉換，只留一個分支（「只正規化」的消融） |
| `--mr_norm 0` | 1 | 關掉 instance norm |
| `--cnn_kernel` / `--cnn_init` / `--cnn_freeze` | 4 / db2 / 0 | CNN 濾波器長度、初始化、是否固定；從 db2 初始化時 kernel 必須是 4 |

### 變體（`run_matrix.VARIANTS`）

| 變體 | 參數 | 回答的問題 |
|---|---|---|
| `base` | `--model <backbone>` | 原始 backbone（有時間特徵） |
| `plain` | DWT `--dwt_no_decomp 1 --mr_norm 0` | 包裝器本身（不傳時間特徵）的影響 |
| `norm` | DWT `--dwt_no_decomp 1` | 只加 instance norm |
| `dwt` | DWT | 小波分解；**小波的貢獻要看 dwt 對 norm** |
| `dwt_nonorm` | DWT `--mr_norm 0` | 不正規化的小波 |
| `cnn` | CNN `--cnn_init db2` | 可學習濾波器 |
| `cnn_rand` | CNN `--cnn_init random` | 隨機初始化的濾波器 |

Backbone 內建的正規化不同：iTransformer 和 TSMixer（RevIN，`--use_norm 1`）本來就有 instance norm；DLinear、Transformer、Autoformer 沒有。所以每個比較都需要 `norm` 這一欄。

## 改動時要一起改的地方

- **新增支援的 backbone**：`layers/MultiRes_Branch.SUPPORTED_BACKBONES` 和 `layers/graph_spec.BACKBONES` 要一致（`tests/test_graph.py` 會檢查）；要進實驗矩陣再加到 `run_matrix.BACKBONES`；GUI 的選單在頁面的 `BB`。
- **backbone 不能原地修改 `x_enc`**：CNN 包裝器後面的輸入需要梯度，`x_enc /= stdev` 會讓 backward 壞掉（iTransformer、PatchTST、TimeMixer 修過）。新 backbone 要跑 `tests/test_multires.py::test_backward`。
- **改 DWT 長度公式**：`layers/DWT_Decomposition.py`、`layers/graph_spec.py:dwt_len/idwt_len` 和頁面的 `T` 目錄。

## 測試

`python tests/test_multires.py`（CPU 約 1 分鐘）：五個 backbone 的形狀、奇數長度、MS、DWT 完美重建、CNN 從 db2 初始化的重建、兩個包裝器的 backward。`tests/test_graph.py` 確認 Graph 模型在標準圖上和 `models/DWT.py` 輸出完全相同。

## 已知限制

- 114 上報告的數字是修正前的程式跑的（MS 反正規化、`label_len` 超過子頻段長度、seed 沒生效），不能和新結果混用。
- `--dwt_level` > 1 在包裝器裡可以用，但 GUI 和 `run_matrix.py` 還沒開放。
