# DWT v.s. CNN as preprocessing on time-series forecasting models
[開發文件（功能索引）](doc/dev/README.md) · [上游模型本機評分表](doc/reproduction.md) · [重跑與 GUI 測試](doc/replay_guide.md) · [論文核對](doc/model_audit.md)

本實驗目標是把 DWT 接到既有的 time-series forecasting backbone 前，驗證這種方法相較於 CNN 前處理、以及不做前處理（baseline），能否穩定帶來效益。

**實驗矩陣**：backbone（DLinear、TSMixer、Transformer、Autoformer、iTransformer）× 前處理（none、norm-only、DWT、CNN），資料集為 ETT-small、exchange、weather、ILI，每組 4 個 `pred_len`、3 個 seed。細節與優先順序見 `HANDOFF.md`。

## 實驗環境

| 項目 | 版本 / 型號 |
|---|---|
| OS | Windows（Docker 走 WSL2 backend） |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU（Blackwell 架構，`sm_120` / compute capability 12.0） |
| Python | 3.11 |
| PyTorch | 2.14.0（`+cu132`，對應 CUDA 13.2） |

> ⚠️ RTX 5070（Blackwell）需要支援 `sm_120` 的 PyTorch build。官方 PyPI 的 `cu132` index 下的 wheel 已驗證可用；**不要**使用 `torch==2.5.1` + `cu121` 組合，該組合不支援 `sm_120`，會導致 CUDA kernel 錯誤或退化成 CPU-only。

## Getting Started

### Prepare Data

完整資料集可從 [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing)、[[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy) 或 [[Hugging Face]](https://huggingface.co/datasets/thuml/Time-Series-Library) 取得，下載後放到 `./dataset`。本實驗只使用其中的 `ETT-small`、`exchange`、`weather` 三個子集。

### Installation

1. Clone this repository.
   ```bash
   git clone <this-repo-url>
   cd Time-Series-Library
   ```

2. Create a new Conda environment.
   ```bash
   conda create -n tslib python=3.11
   conda activate tslib
   ```

3. Install PyTorch（對應 RTX 5070 / `sm_120`）
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu132
   ```

4. Install remaining dependencies
   ```bash
   pip install -r requirements.txt
   ```

### Docker Deployment

**前置需求**（Windows + Docker Desktop, WSL2 backend）：

- Windows 10/11（保持最新更新）
- NVIDIA GPU 驅動程式為最新版（支援 WSL 2 GPU Paravirtualization，從 [NVIDIA 官網](https://developer.nvidia.com/cuda/wsl) 下載，不需要另外在 WSL 內裝驅動）
- WSL 2 核心為最新版
- Docker Desktop 的 **WSL 2 backend** 已啟用

**檢查目前是否已啟用 GPU 支援**：

1. 更新 WSL 2 核心（在 PowerShell 執行）：
   ```powershell
   wsl --update
   ```
2. 確認 Docker Desktop 是否使用 WSL 2 backend：打開 Docker Desktop → **Settings → General** → 確認 **「Use the WSL 2 based engine」** 已勾選（新版 Docker Desktop 在支援 WSL 2 的系統上預設就是勾選的，此選項可能不會顯示，代表已啟用）。
3. 用官方驗證指令實測 GPU 是否真的能被 container 看到：
   ```bash
   docker run --rm -it --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark
   ```
   如果印出你的 GPU 型號（例如 `GeForce RTX 5070 Laptop GPU`）跟模擬結果，代表 GPU 支援已經正常運作，可以跳到下方 build 步驟。

**如果沒有啟用（步驟 2 沒勾選，或步驟 3 抓不到 GPU）**：

1. 到 [NVIDIA 官網](https://developer.nvidia.com/cuda/wsl) 下載並安裝支援 WSL 2 GPU-PV 的最新驅動程式（安裝在 **Windows** 上即可，不用在 WSL 內單獨裝）。
2. 打開 Docker Desktop → **Settings → General** → 勾選 **「Use the WSL 2 based engine」** → **Apply & Restart**。
3. 重新執行上面步驟 1 的 `wsl --update`，並重開機。
4. 重新執行步驟 3 的驗證指令，確認 GPU 能被抓到。

> 這個 GPU-PV 機制是 Docker Desktop 內建的，**不需要**在 WSL 2 裡另外安裝 NVIDIA Container Toolkit——那是給「不用 Docker Desktop、直接在 WSL 2 裡裝原生 Docker Engine」的情境用的。本專案假設你是用 Docker Desktop。

**確認上面驗證通過後**，再 build 本專案的 container：

```bash
docker compose -f docker-compose.yml up -d --build

mkdir -p dataset
docker cp ./dataset tslib:/workspace/dataset
docker exec -it tslib bash

# 驗證 GPU 是否正確掛進本專案的 container
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Quick Test

```bash
# 1. DWT / CNN 包裝器的單元測試（CPU 即可，約 1 分鐘）
python tests/test_multires.py

# 2. 單一 run：ETTh1, pred_len 96, DLinear + DWT
python -u run.py --task_name long_term_forecast --is_training 1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --data ETTh1 --features M \
  --model_id ETTh1_96_96_DLinear_dwt_s2021 --model DWT --backbone_model DLinear \
  --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --itr 1
```

沒有 GPU 時加 `--no_use_gpu`。

## 資料集說明

- **ETT-small**（`ETTh1` / `ETTh2` / `ETTm1` / `ETTm2`）：電力變壓器資料集（Electricity Transformer Temperature），涵蓋 2016/07–2018/07。每筆記錄包含 7 個特徵：1 個油溫（oil temperature, °C）+ 6 個電力負載（power load）特徵。`h` 版本每小時取樣一次，`m` 版本每 15 分鐘取樣一次。
- **exchange**：8 個國家（Australia、UK、Canada、Switzerland、China、Japan、New Zealand、Singapore）1990–2016 年的每日匯率，數值為相對匯率比值，無特定物理單位，每日取樣一次。
- **weather**：德國 Max Planck Biogeochemistry Institute 氣象站 2020 年資料，包含 21 種氣象指標（氣溫、氣壓、濕度、風速等，各自單位不同），每 10 分鐘取樣一次。

## Long-term forecast v.s. Short-term forecast

TSLib 原生把這兩者當成不同的 task（`--task_name long_term_forecast` / `--task_name short_term_forecast`），背後對應不同的 `Exp_*` 類別與評估邏輯：

| | Long-term forecast | Short-term forecast（TSLib 原生） |
|---|---|---|
| 對應 Exp 類別 | `exp_long_term_forecasting.py` | `exp_short_term_forecasting.py` |
| 典型資料集 | ETT / exchange / weather / electricity / traffic 等 | M4（不同頻率：yearly / quarterly / monthly / weekly / daily / hourly） |
| 預測長度（`pred_len`） | 固定值，常見 96 / 192 / 336 / 720 | 依 M4 各子集頻率而定，通常較短 |
| 評估指標 | MSE / MAE | SMAPE / MASE / OWA |

> ⚠️ TSLib 原生的 `short_term_forecast` 是綁定 M4 資料集設計的，跟本實驗用的 ETT-small / exchange / weather 不是同一套邏輯。本實驗的「short-term」組別，實務上是**同一批資料集、用較短的 `pred_len`**（對照較長的 `pred_len` 跑「long-term」），而不是真的切去跑 M4 的 `short_term_forecast` task。long/short `pred_len` 沿用TSLib 原生的設定。

## 執行指令

前處理不需要新的 experiment class：`models/DWT.py` 與 `models/CNN.py` 都是一般的 TSLib 模型，由 `exp_long_term_forecasting.py` 直接驅動。

| 變體 | 指令參數 | 用途 |
|---|---|---|
| `base` | `--model <backbone>` | 原始 backbone |
| `plain` | `--model DWT --dwt_no_decomp 1 --mr_norm 0 --backbone_model <b>` | 不正規化、不轉換、不傳時間特徵（分離「時間特徵」的影響） |
| `norm` | `--model DWT --dwt_no_decomp 1 --backbone_model <b>` | 只有 instance norm、不做轉換（分離 norm 與小波的貢獻） |
| `dwt` | `--model DWT --backbone_model <b>` | db2 單層 DWT + 兩分支 |
| `dwt_nonorm` | `--model DWT --mr_norm 0 --backbone_model <b>` | DWT 但不做 instance norm |
| `cnn` | `--model CNN --backbone_model <b>` | 可學習雙分支濾波器（db2 初始化） |
| `cnn_rand` | `--model CNN --cnn_init random --backbone_model <b>` | 同上，隨機初始化 |

其他參數：`--wavelet`、`--dwt_level`、`--cnn_kernel`、`--cnn_freeze`、`--seed`。

```bash
# 列出 P0 實驗矩陣（不執行）
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --dry_run
# 執行（已完成的 run 會自動略過，可中斷後續跑）
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going
# 多張 GPU 平行：每張卡同時 2 個 run，每個 run 的輸出寫到 logs/run_matrix/<model_id>.log
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going --gpus 0 1 --per_gpu 2
# 各資料集的頻率特性（細節頻段能量占比等）：results_dwt_vs_cnn/spectral.csv
python scripts/dwt_vs_cnn/spectral_stats.py
# 資料特性（趨勢／季節強度、ADF 平穩性、訓練→測試的水準漂移與尺度比、高頻占比、可預測性、通道相關）：results_dwt_vs_cnn/traits.csv
python scripts/data_traits.py
# 不用訓練的基準：Naive（重複最後一個值）、SNaive（重複上一個週期）、Mean，用 TSLib 相同的測試視窗與標準化
python scripts/baselines.py [--datasets ETTh1 ILI]
# 彙整成表格（含 Wilcoxon 檢定、參數量／每 epoch 秒數、增益與高頻占比的相關、相對 SNaive 的幾何平均）
python scripts/dwt_vs_cnn/collect_results.py
```

基準的 model_id 是 `<資料集>_<seq>_<pred>_<Naive|SNaive|Mean>_base_s0`，和其他 run 寫在同一個結果檔。`collect_results.py` 把每個 run 的 MSE/MAE 除以同資料集、同預測長度的 SNaive（`rel_mse`、`rel_mae`，小於 1 才算贏過基準），再取幾何平均（GIFT-Eval、M4 OWA 的做法）。週期：一天以下的取樣用一天的步數，日資料用 7、週資料用 52、月資料用 12；週期比 seq_len 長時（Weather 144 > 96、ILI 52 > 36）SNaive 退回 Naive。

### 機率預測

`models/Prob.py` 在任何點預測模型外面包一個分布頭：原模型給出點預測 μ，分布頭讀取 instance-normalized 的輸入窗和 μ，輸出分布的其餘部分。

| `--prob_head` | 輸出 | 訓練損失 |
|---|---|---|
| `quantile`（預設） | 分位數（預設 0.05…0.95，`--quantiles` 可改，一定含 0.5）；μ 是中位數，其他分位數用累加的正偏移產生，不會交叉 | pinball loss |
| `gaussian` | N(μ, σ) | β-NLL（β = 0.5，比一般 NLL 穩定） |
| `student_t` | Student-t(ν > 2, μ, σ)，尾巴較厚 | NLL |

```bash
python -u run.py ... --model Prob --prob_model DLinear --prob_head quantile           # 任何模型都可以包
python -u run.py ... --model Prob --prob_model DWT --backbone_model DLinear --prob_head gaussian
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --prob_head quantile             # model_id 加 _cfg-pq（pg、pt）
```

測試時照常報 MSE/MAE（用中位數或平均），另外在結果檔同一行加上 `crps`、`cov80`、`width80`：
- `crps`：用分位數格點近似的 CRPS（2 × 各分位數 pinball loss 的平均）。點預測的 CRPS 就是 MAE，所以 CRPS < MAE 代表分布有幫助。
- `cov80`：真值落在 10%–90% 區間的比例，越接近 0.8 越好。
- `width80`：該區間的平均寬度。

區間存成 `results/<setting>/q_lo.npy`、`q_hi.npy`，GUI 的預測檢視會畫成淡色帶。`collect_results.py` 另外產生一張機率預測的表。這是「在點預測模型上加分布頭」的做法（類似 ProbTS 的點模型基準），不是 DeepAR、TimeGrad、CSDI 這類原生機率架構。

要跑的任務清單見 `HANDOFF.md`。

### GUI：節點編輯器與實驗排程器

```bash
python gui/server.py --open      # http://127.0.0.1:8765，沒有 CUDA 時自動加 --no_use_gpu
python gui/server.py --fake      # 不跑訓練，用模擬的 run 試介面
```

在畫布上拖元件、接線（形狀相同才接得上，接不上會建議插入的形狀工具），按「加入排程」。排程器依「執行槽」同時跑多個 run（預設每張看得到的 GPU 一個；排程器分頁可以改 GPU 編號和每張卡同時跑幾個，或啟動時給 `--gpus 0,1 --per_gpu 2`；沒有 GPU 時是 CPU 行程數），可以暫停、調整順序、看 loss 曲線與 log；結果比較、小波視覺化、預測檢視讀的是本機的結果檔與資料集。佇列存在 `gui_state/`，重開伺服器會接著排。直接用瀏覽器打開 `gui/static/index.html` 是示範模式（資料是模擬的）。第一次打開會跳出互動導覽，可以跳過；右上角「導覽」可以再看一次（網址加 `?tour=0` 不顯示）。

- **自己的資料**：點資料集節點，在屬性面板下方上傳 CSV（第一欄 `date` 且時間遞增，其他欄都是數值、沒有空值；最後一欄當目標）。檔案存到 `dataset/user/<名稱>.csv`，`dataset/user/index.json` 記下欄數、頻率、週期、預設 seq_len 與放得下的預測長度。執行時當成 TSLib 的 `custom` 資料（切 70/10/20），指令多帶 `--target`、`--freq`。
- **匯出／匯入**：「匯出」把整張圖、GUI 推導出的設定（`cfg`）、資料集資訊（上傳的資料附 SHA-256）和後端產生的全部指令存成 `<名稱>.tsgui.json`；「匯入」載回畫布（不認得的節點或參數會拒絕或略過）。沒有 GUI 時用 `python scripts/run_experiment.py <檔案> [--dry_run]` 照檔案跑，指令和 model_id 跟排程器一樣，已完成的 run 會略過。
- **資料特性**：「資料特性」分頁（或資料集節點的按鈕）列出每個資料集的趨勢強度、季節強度、平穩比例（ADF）、訓練到測試的水準漂移與尺度比、高頻占比、可預測性、通道相關，參考 TFB 的特性分析。第一次算完存在 `gui_state/traits/`。有 `results_dwt_vs_cnn/traits.csv` 時，`collect_results.py` 會算各特性和「dwt 對 norm」「norm 對 base」增益的 Spearman 相關（資料集少，只當線索）。
- **機率預測**：「訓練 / 評估」節點的「預測型式」選 quantile、gaussian 或 student_t，排程器會多顯示 CRPS 和 80% 區間的覆蓋率，預測檢視畫出區間帶。
- **基準**：「結果比較」選「相對 SNaive 基準」，看每個模型比季節性 naive 好多少；「計算基準」會排一個 `scripts/baselines.py` 工作，幾秒就跑完。

跟固定包裝器（base、norm、dwt、dwt_nonorm、cnn、cnn_rand）結構相同的圖照原本的 `--model DWT/CNN` 跑，model_id 也跟 `run_matrix.py` 一樣。其他的圖（各頻段不同 backbone、形狀工具、串接多個 DWT/CNN、backbone 指定輸出長度等）用通用的 `models/Graph.py` 跑：伺服器把圖存成 `gui_state/graphs/<雜湊>.json`，指令是 `--model Graph --graph_spec <檔案>`，model_id 是 `<資料集>_<seq>_<pred>_<backbone 或 Mixed>_graph_s<seed>_cfg-g<雜湊前 8 碼>`。形狀規則在 `layers/graph_spec.py`（網頁裡有同樣的一份），每個預測長度都會檢查。

### 跑上游的範例腳本

`scripts/<task>/` 底下的 `.sh` 寫死了 `CUDA_VISIBLE_DEVICES`（很多是 2～7，單 GPU 的機器會直接找不到卡），而且不能挑子集或改參數。用 `scripts/run_script.py` 包著跑，不必改腳本：

```bash
# 列出腳本會跑哪些 run（可以給檔案、資料夾或 glob）
python scripts/run_script.py scripts/long_term_forecast/ETT_script --list
# 只跑 PatchTST 的 pred_len 96、改 epoch 數、跳過 result_*.txt 已有的、失敗繼續、每個 run 存 log
python scripts/run_script.py 'scripts/long_term_forecast/*/PatchTST*.sh' --pred_len 96 \
    --set train_epochs=3 --skip_done --keep_going --log_dir logs/scripts
# 只印出指令；--gpu 1 指定卡，--cpu 強制 CPU（找不到 GPU 時會自動改用 CPU）
python scripts/run_script.py scripts/long_term_forecast/ILI_script/Autoformer.sh --dry_run
```

其他選項：`--only <model_id 正規式>`、`--model`、`--unset <參數>`、`--keep_script_gpu`（照腳本原本的 GPU 編號）。

### Inspect the project structure:

```
Time-Series-Library/
├── README.md                     # Official README with tasks, leaderboard, usage
├── requirements.txt              # pip dependency list for quick environment setup
├── LICENSE / CONTRIBUTING.md     # Upstream license and contribution guide
├── run.py                        # Unified entry that parses args and dispatches tasks
├── exp/                          # Task pipelines wrapping train/val/test
│   ├── exp_basic.py              # Experiment base class, registers models, builds flows
│   ├── exp_long_term_forecasting.py    # Long-term forecasting logic
│   ├── exp_short_term_forecasting.py   # Short-term forecasting logic
│   ├── exp_imputation.py               # Missing-value imputation
│   ├── exp_anomaly_detection.py        # Anomaly detection
│   ├── exp_classification.py           # Classification
│   └── exp_zero_shot_forecasting.py    # LTSM zero-shot evaluation
├── data_provider/                # Dataset loaders and splits
│   ├── data_factory.py           # Chooses the proper DataLoader per task
│   ├── data_loader.py            # Generic TS reader with sliding-window logic
│   ├── uea.py / m4.py            # Parsers for UEA, M4 and other formats
│   └── __init__.py               # Exposes factory interfaces upward
├── models/                       # All model implementations
│   ├── TimesNet.py, TimeMixer.py # Main forecasting models
│   ├── Chronos2.py, TiRex.py     # LTSM zero-shot models
│   └── __init__.py               # Enables name-based instantiation inside exp
├── layers/                       # Reusable attention / conv / embedding blocks
│   ├── Transformer_EncDec.py     # Transformer stacks
│   ├── AutoCorrelation.py        # Auto-correlation operator
│   ├── MultiWaveletCorrelation.py# Frequency-domain unit
│   └── Embed.py etc.             # Shared primitives
├── utils/                        # Utility toolbox
│   ├── metrics.py                # MSE / MAE / DTW and other metrics
│   ├── tools.py                  # General helpers such as EarlyStopping
│   ├── augmentation.py           # Augmentations for classification / detection
│   ├── print_args.py             # Unified argument printer
│   └── masking.py / losses.py    # Task-specific helpers
├── scripts/                      # Bash recipes for reproducible experiments
│   ├── long_term_forecast/       # Long-term forecasting per dataset/model
│   ├── short_term_forecast/      # M4 and other short-term scripts
│   ├── imputation/               # Imputation scripts
│   ├── anomaly_detection/        # SMD / SMAP / SWAT detection scripts
│   ├── classification/           # UEA classification scripts
│   └── exogenous_forecast/       # TimeXer exogenous forecasting flow
├── tutorial/                     # TimesNet tutorial notebook and figures
└── pic/                          # README figures (dataset overview, etc.)
```

### Understand the project architecture:

- **E2E flow**: configure experiments via `scripts/*.sh` → run `python run.py ...` → `run.py` parses arguments and selects the proper `Exp_*` via `task_name` → the experiment builds datasets through `data_provider`, instantiates networks from `models`, and drives train/val/test with utilities in `utils` → metrics and checkpoints are written to `./checkpoints`.
- **Experiment layer (`exp/`)**: `Exp_Basic` registers models and devices; subclasses implement `_get_data`, `train`, and `test` to encapsulate task-specific differences so the same model can be reused.
- **Model & layer layer (`models/` + `layers/`)**: model files define architectures, while reusable attention/conv/frequency components live in `layers/` to minimize duplication.
- **Data layer (`data_provider/`)**: `data_factory` returns the correct `Dataset/DataLoader`; `data_loader` handles windowing, masking, and sampling, with arguments controlling window length, missing ratio, anomaly ratio, etc.
- **Script layer (`scripts/`)**: bash scripts capture paper configurations (dataset, window, model, GPU) for reproducibility and serve as templates for custom runs.
- **Utility layer (`utils/`)**: `metrics` centralizes evaluation, `tools` bundles essentials like `EarlyStopping` and `adjust_learning_rate`, while `augmentation`/`masking` cover task-specific preprocessing.
- **Learning path**: recommended reading order is `scripts -> run.py -> exp/exp_basic.py -> corresponding Exp subclass -> data_provider -> models`, using `tutorial/TimesNet_tutorial.ipynb` as a guided walkthrough before diving deeper.

## Citation

If you find this repo useful, please cite our paper.

```
@inproceedings{wu2023timesnet,
  title={TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis},
  author={Haixu Wu and Tengge Hu and Yong Liu and Hang Zhou and Jianmin Wang and Mingsheng Long},
  booktitle={International Conference on Learning Representations},
  year={2023},
}

@article{wang2024tssurvey,
  title={Deep Time Series Models: A Comprehensive Survey and Benchmark},
  author={Yuxuan Wang and Haixu Wu and Jiaxiang Dong and Yong Liu and Mingsheng Long and Jianmin Wang},
  booktitle={arXiv preprint arXiv:2407.13278},
  year={2024},
}
```

## Acknowledgement

This library is constructed based on the following repos:

- Forecasting: https://github.com/thuml/Autoformer.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://github.com/thuml/Flowformer.

All the experiment datasets are public, and we obtain them from the following links:

- Long-term Forecasting and Imputation: https://github.com/thuml/Autoformer.

- Short-term Forecasting: https://github.com/ServiceNow/N-BEATS.

- Anomaly Detection: https://github.com/thuml/Anomaly-Transformer.

- Classification: https://www.timeseriesclassification.com/.

## All Thanks To Contributors

<a href="https://github.com/thuml/Time-Series-Library/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=thuml/Time-Series-Library" />
</a>