# 模型與元件審查（2026-12-16）

範圍：`models/` 全部 44 個檔案與 `layers/` 共用元件。論文連結取自上游 README。

[復現評分表](reproduction.md)記錄本機分數與差距。[上游 README](https://github.com/thuml/Time-Series-Library#main-result) 對應 40 篇來源、41 個模型檔。下載 38 份 PDF。Crossformer 和 MICN 透過搜尋索引讀取 OpenReview 的 PDF 文字，部分表格解析不完整。下表是主要元件與實驗條件的初步核對，尚未逐式驗證每個分支。DWT、CNN、Graph 為專題實作，只跑相容性測試。

**舊權重需重訓。** TSMixer 改過參數結構。FreTS、FEDformer、Koopa、TimeFilter 等即使能載入舊檔，計算結果也會不同。分類、M4、MSL 的資料切分也已改動。

## 一、已修正的 bug（commit 1aa7eb1）

| 位置 | 問題 | 影響 |
|---|---|---|
| `layers/Pyraformer_EncDec.py` | `DataEmbedding(enc_in, d_model, dropout)` 把 dropout 傳進第三個參數 `embed_type`。時間特徵（timeF，-0.5～0.5 的浮點數）被轉成整數索引，全部變成 0 | Pyraformer 的時間嵌入一直是常數，等於沒用時間特徵 |
| `layers/SelfAttention_Family.py` ProbAttention | 回傳 `[B, H, L, D]`，但 `AttentionLayer` 用 `view(B, L, -1)` 當成 `[B, L, H, D]`，把 head 和時間步交錯打亂 | Informer 的注意力輸出在時間軸上錯位。參考實作只在 decoder self-attention 刻意 mix，encoder 不 mix；現在統一成不 mix |
| 同上 `_prob_QK` | `.squeeze()` 沒指定維度，B 或 H 為 1 時會一起被壓掉 | `n_heads=1` 時形狀錯誤 |
| `models/TimeMixer.py` | `run.py` 預設不降採樣（`down_sampling_layers=0`、method None）時直接崩潰；多尺度混合本來就需要至少兩個尺度 | 改成建構時就報錯，並說明需要的參數（論文設定 3 層、window 2、avg） |
| `models/TSMixer.py` | 論文附錄 B 的長期預測包含 RevIN | 加上 RevIN（`--use_norm`，預設開；`--use_norm 0` 只停用外層正規化）。**這會改變專題的 TSMixer baseline**，見 HANDOFF |

## 二、本地驗證

使用 34 個非預訓練模型做合成資料前向與反向測試。ETSformer 要求兩端層數相同，TimeMixer 設定三層平均降採樣，Koopa 測試以固定頻帶代替讀檔，真實訓練由訓練資料選頻帶。七個預訓練封裝皆以已驗證權重跑完整段 ETTh1 單變量測試。

## 三、模型及對應來源

| 程式 | 論文 | 主要元件、變更與限制 |
|---|---|---|
| [Autoformer](../models/Autoformer.py) | [原文](https://arxiv.org/pdf/2106.13008) | 序列分解、移動平均和延遲聚合。重跑填補與 MSL，不能用這些分數驗證原文的長期預測表。 |
| [Chronos](../models/Chronos.py) | [原文](https://arxiv.org/pdf/2403.07815) | 載入 Chronos-Bolt Base，輸出分位數後聚合。原連結介紹的是離散 token 版 Chronos，權重代際不同。 |
| [Chronos2](../models/Chronos2.py) | [原文](https://arxiv.org/pdf/2510.15821) | 多變量上下文與分位數預測。單變量 OT 測試沒有驗證跨序列學習增益。 |
| [Crossformer](../models/Crossformer.py) | [原文](https://openreview.net/pdf?id=vSVLM2j9eie) | 分段嵌入與兩階段注意力，跨通道透過 router 聚合。表 7 的 ETTh1 預測長度為 24、48、168、336、720，不能直接套用於上游的 96 步。 |
| [DLinear](../models/DLinear.py) | [原文](https://arxiv.org/pdf/2205.13504.pdf) | 移動平均分成趨勢及殘差，各有一個線性映射。預設跨通道共用權重，回看 336。 |
| [ETSformer](../models/ETSformer.py) | [原文](https://arxiv.org/pdf/2202.01381) | 指數平滑與 Fourier 季節分量。對齊編碼器及解碼器深度，以 gather 選出各通道的頻率，頻率表和索引在同一裝置。 |
| [FEDformer](../models/FEDformer.py) | [原文](https://arxiv.org/pdf/2201.12740) | 式 4 和 7。修正抽樣頻率回填、V 路徑與注意力軸，解碼長度改用 label_len。Wavelets 子分支未單獨復現。 |
| [FiLM](../models/FiLM.py) | [原文](https://arxiv.org/pdf/2205.08897) | Legendre 投影、頻譜卷積與多尺度重建。移除寫死的 CUDA 裝置，狀態跟隨輸入。 |
| [FreTS](../models/FreTS.py) | [原文](https://arxiv.org/pdf/2311.06184.pdf) | 複數矩陣乘法取代只取對角線的 einsum，整數 0 可啟動通道分支。表 2 採 min-max 與 MAE、RMSE。 |
| [Informer](../models/Informer.py) | [原文](https://arxiv.org/pdf/2012.07436) | ProbSparse 與蒸餾。先前修正軸順序及單一 head，分類實驗不代表原文的長序列結果。 |
| [KANAD](../models/KANAD.py) | [原文](https://arxiv.org/pdf/2411.00278) | 餘弦階次基底與卷積重建。只支援異常偵測。原文的事件評估與逐點 F1 分開解讀。 |
| [Koopa](../models/Koopa.py) | [原文](https://arxiv.org/pdf/2305.18803.pdf) | 頻譜遮罩、變動及固定 Koopman 算子。依附錄用 T/2 分段，修正奇數長度與前補齊後的還原。 |
| [LightTS](../models/LightTS.py) | [原文](https://arxiv.org/pdf/2207.01186) | IEBlock 與連續、間隔抽樣。檢驗 ETTh1 多變量預測。 |
| [MICN](../models/MICN.py) | [原文](https://openreview.net/pdf?id=zt53IDUR1U) | 多尺度分解、下採樣卷積及等距卷積。修復歷史標記與預測段的對接。附錄 A.2 設定單層 MIC，卷積核 12 和 16，對應 d_layers=1。 |
| [MSGNet](../models/MSGNet.py) | [原文](https://arxiv.org/pdf/2401.00423) | 以頻譜挑選尺度並學習跨變量圖。主要元件是 ScaleGraphBlock 與 MSGBlock。 |
| [Mamba](../models/Mamba.py) | [原文](https://arxiv.org/pdf/2312.00752) | 選擇性狀態空間。Mamba 與 MambaSimple 共用一篇來源。原文未提供 ETTh1 直接基準，前者在缺少 CUDA 擴充時可用 PyTorch 遞推。兩者均要求 pred_len ≤ seq_len，超出會明確報錯。 |
| [MambaSimple](../models/MambaSimple.py) | [原文](https://arxiv.org/pdf/2312.00752) | 純 PyTorch 的殘差堆疊及 RMSNorm。與 Mamba 的單層時間序列封裝分開計分。 |
| [MambaSingleLayer](../models/MambaSingleLayer.py) | [原文](https://arxiv.org/pdf/2604.15174) | MambaSL 分類。靜態與時變 B、C 和時間步長可切換。JapaneseVowels 由頭訓練，不使用作者保存的最佳權重。 |
| [Moirai](../models/Moirai.py) | [原文](https://arxiv.org/pdf/2402.02592) | uni2ts 的 Moirai 2.0 Small，按變量預測。上游連結為初代論文，不能直接對照其數字。 |
| [MultiPatchFormer](../models/MultiPatchFormer.py) | [原文](https://www.nature.com/articles/s41598-024-82417-4.pdf) | 多尺度 patch、時間與通道注意力。ETTh1 的長度 96 預測以多變量表對照。 |
| [Nonstationary_Transformer](../models/Nonstationary_Transformer.py) | [原文](https://arxiv.org/pdf/2205.14415) | 以 Projector 推估 τ 與 δ 並還原非平穩訊息。分類缺少專屬上游腳本，沿用 TimesNet 訓練參數。 |
| [PAttn](../models/PAttn.py) | [原文](https://arxiv.org/pdf/2406.16964) | 切片、線性投影、注意力及展平輸出。只驗證論文的 PAttn 基線，沒有重跑語言模型消融。 |
| [PatchTST](../models/PatchTST.py) | [原文](https://arxiv.org/pdf/2211.14730) | 每個通道獨立切片，長度 16、步幅 8。表 3 的 /42 使用 336 輸入，/64 使用 512。補上獨立 head dropout。 |
| [Pyraformer](../models/Pyraformer.py) | [原文](https://dsg.tuwien.ac.at/~sd/papers/ICLR_2022_SD_Pyraformer.pdf) | 金字塔跨尺度連結及遮罩。先前修正 DataEmbedding 的參數位置。本地測試使用一般 PyTorch 路徑。 |
| [Reformer](../models/Reformer.py) | [原文](https://arxiv.org/pdf/2001.04451) | LSH 注意力套用到預測編碼器。原文的長文本任務與可逆殘差網路沒有 ETTh1 同設定分數。 |
| [SCINet](../models/SCINet.py) | [原文](https://arxiv.org/pdf/2106.09305) | 奇偶分割及遞迴互動。移除對模型輸出額外加零的做法，只輸出預測區間。 |
| [SegRNN](../models/SegRNN.py) | [原文](https://arxiv.org/pdf/2308.11200.pdf) | 分段 GRU 與平行解碼。表 4 的回看 720、段長 48、MAE 損失及三輪後 0.8 衰減，另列上游 96/24。 |
| [Sundial](../models/Sundial.py) | [原文](https://arxiv.org/pdf/2502.00816) | 使用 128M 權重，從生成樣本取平均。固定遠端程式碼版本，使用 Transformers 4.40.1。 |
| [TSMixer](../models/TSMixer.py) | [原文](https://arxiv.org/pdf/2303.06053.pdf) | 第 7–8 頁與附錄 B。時間混合一層，特徵混合兩層，兩個殘差分支前各自按時間和變量做 BatchNorm，外層使用可逆正規化。 |
| [TemporalFusionTransformer](../models/TemporalFusionTransformer.py) | [原文](https://arxiv.org/pdf/1912.09363) | 變量選擇、門控殘差與時間融合。移除預測前多餘零列。欄位配置目前只定義 ETTh1 與 ETTm1。 |
| [TiDE](../models/TiDE.py) | [原文](https://arxiv.org/pdf/2304.08424.pdf) | 殘差 MLP 時間編碼及解碼器。比較時需要另外核對協變量與歷史長度。 |
| [TiRex](../models/TiRex.py) | [原文](https://arxiv.org/pdf/2505.23719) | 使用 TiRexZero 的 torch 後端及原作者 checkpoint。短預測範例無法驗證長視窗泛化。 |
| [TimeFilter](../models/TimeFilter.py) | [原文](https://arxiv.org/pdf/2501.13041) | 式 16–18。修正 gate 熵的歸約軸、逐 patch 專家重要性與訓練損失。補齊各通道尾段，向量化三類遮罩。 |
| [TimeMixer](../models/TimeMixer.py) | [原文](https://arxiv.org/pdf/2405.14616) | 多尺度過去分解、季節與趨勢混合、未來預測。選配 DFT 改成逐樣本、逐通道沿時間頻率選取，保留奇數長度。 |
| [TimeMoE](../models/TimeMoE.py) | [原文](https://arxiv.org/pdf/2409.16040) | 50M 稀疏專家模型。取生成序列末段並反正規化。固定遠端程式碼版本。 |
| [TimeXer](../models/TimeXer.py) | [原文](https://arxiv.org/pdf/2402.19072) | 內生切片和全域 token 連接外生變量。對照多變量 ETTh1 表，不混用單目標外生實驗。 |
| [TimesFM](../models/TimesFM.py) | [原文](https://arxiv.org/pdf/2310.10688) | 套件改用有 2.5 API 的版本。實測權重為 2.5 200M，與初代 TimesFM 論文分開。 |
| [TimesNet](../models/TimesNet.py) | [原文](https://arxiv.org/pdf/2210.02186) | 頻譜週期選擇與二維卷積。已跑四項任務，單一遮罩率不能和論文四種遮罩率平均相比。 |
| [Transformer](../models/Transformer.py) | [原文](https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) | 多頭縮放點積、位置嵌入和前饋層。原論文是翻譯任務，時間序列預測沒有其原始 BLEU 可比性。 |
| [WPMixer](../models/WPMixer.py) | [原文](https://arxiv.org/pdf/2412.17176) | 可逆小波分解、分頻帶 token 與特徵混合。讓 ETTh1 腳本指定 db2、兩層、tfactor 5、dfactor 8。依附錄分開設定 mixer 與嵌入 dropout。 |
| [iTransformer](../models/iTransformer.py) | [原文](https://arxiv.org/pdf/2310.06625) | 變量為 token、沿歷史長度投影，結尾還原各變量尺度。使用作者 ETTh1 96→96 腳本設定。 |

## 四、補充審查（2026-12-16，claude 分支 9b79b9e）

核對第三節是否漏掉論文寫明的元件或設定。方法：把論文的方法與實作細節段落和程式逐項比對；論文寫得不清楚的，以作者公開的程式為準。重跑結果在 [paper_checks.md](paper_checks.md)（`python scripts/paper_checks.py`）。

| 位置 | 論文寫的 | 原本的程式 | 修正 |
|---|---|---|---|
| `models/PatchTST.py` | 第 3.1 節：可學習的加性位置編碼 W_pos；附錄 A.1.4：注意力區塊用 BatchNorm（引 Zerveas et al.） | 固定的 sin/cos 位置編碼；層內用 LayerNorm（只有最後一層後面是 BatchNorm） | 預設照論文；`--patchtst_paper 0` 回到 TSLib 版本 |
| `models/FEDformer.py` | 第 4 節：modes M = 64；FEB-w/FEA-w 取 L = 3 | modes 寫死 32、L 寫死 1；`version` 只能在 Python 裡傳，**`run.py` 無法啟用 FEDformer-w** | 新增 `--fed_version Fourier/Wavelets`、`--fed_modes`（預設 64）、`--fed_mode_select`、`--fed_L`（預設 3） |
| `models/WPMixer.py` | 「Instance Normalization」段：分解前、重建後各一次帶仿射參數的 RevIN，**每個小波係數序列也各做一次**；第 238 行：用 SmoothL1Loss 訓練 | 只有外層一次不帶仿射參數的標準化，係數序列沒有 RevIN；重跑用 MSE | 預設照論文與作者程式（`models/wavelet_patch_mixer.py`）；`--wp_revin 0` 回到 TSLib 版本；`--loss SmoothL1` |
| `models/Crossformer.py` | 式 2：線性投影加可學習位置編碼；附錄 D.1：T 不能被 L_seg 整除時在**前面**重複 x₁，輸出取**前** τ 步；附錄 A.3.1：L_seg 從 {6, 12, 24} 搜尋，router 數 c = 10 | 借用 `PatchEmbedding`，**多加了一個固定的 sin/cos 位置編碼**，投影沒有 bias；在後面補值；輸出取後 pred_len 步；L_seg 寫死 12 | 改用專屬的 DSW 嵌入；填補與截取照 D.1；新增 `--cf_seg_len`。router 數沿用 `--factor`（論文設定要傳 `--factor 10`，上游腳本是 3） |
| `models/MICN.py` | 表 1 同時報 MICN-regre 與 MICN-mean（式 3、4） | 只有 regre | 新增 `--micn_mode mean`，寫法照作者程式（未來段趨勢為輸入平均） |
| `models/TiDE.py` | 每個殘差區塊各自有權重 | `[ResBlock(...)] * (n-1)` 讓第 2 層以後共用同一個模組（`e_layers`/`d_layers` ≥ 3 才有影響） | 每層各建一個 |

核對過、沒有發現遺漏：Autoformer（AutoCorrelation 的 top-k 與 roll、my_Layernorm、分解初始化，與作者程式一致）、Transformer、DLinear、iTransformer、TSMixer、SegRNN、Koopa、TiDE 其餘部分。

**影響**：PatchTST、WPMixer、FEDformer、TiDE、Crossformer 在 [reproduction.md](reproduction.md) 的分數是修正前的程式跑的。專題的五個 backbone 不受影響。

Crossformer、MICN 的 PDF 由使用者手動下載（OpenReview 擋自動下載）後核對。MICN 其餘部分（多尺度混合分解、下採樣卷積 stride = kernel = i、等距卷積、轉置卷積、Conv2d 合併、截取）與論文和作者程式一致；Crossformer 的 TSA（含 router）、segment merging、階層式解碼與各層預測相加一致。

**修正後重跑**（2026-12-17，單一 seed，[paper_checks.md](paper_checks.md)）：PatchTST（+0.003）、MICN 兩種模式（+0.002～+0.005）、FEDformer-f 96～336（±0.005）幾乎等於論文；Autoformer ETTm2 四個長度 −0.029～+0.026、Transformer 兩組平均 ±6%、WPMixer +0.012（batch 64，論文 256）在單次執行的誤差範圍內。差最多的是 Crossformer 672→288（+0.033 / +0.040），只跑一次，暫不視為實作問題。FEDformer-w 四個長度與 FEDformer-f 720 因 OOM 失敗（當時 GPU 上另有一個 1.6 GiB 的程式），待 GPU 空出後以同一 batch 32 重跑。

**空卡重跑**（2026-12-19）：FEDformer-f 720 為 0.421 / 0.420，論文 0.421 / 0.415（+0.000 / +0.005）。FEDformer-w 四個長度在空的 6 GiB 卡上仍 OOM：batch 32 時 PyTorch 本身就配置了 5.4 GiB（多小波的 `evenOdd` 矩陣乘法），需要更大的卡，或改 batch 16 做非論文設定的對照。

## 五、新增模型（2026-12-18，從作者程式移植）

上游 TSLib 從 2026 年 4 月起只做維護，以下十個模型由 Claude 從作者公開的程式移植，檔頭註明來源 repo、commit 與授權（皆為 Apache-2.0 或 MIT）。移植時逐行對照作者程式；作者用到的訓練設定（輔助損失、損失函數、學習率排程、週期索引）一併補進共用流程。單元測試在 `tests/test_added_models.py`，論文對照在 `scripts/paper_checks.py`（ETTh1，作者的 ETTh1 腳本設定）。

| 模型 | 來源 | 需要的設定 | 和作者程式的差異 |
|---|---|---|---|
| CycleNet | NeurIPS 2024，ACAT-SCUT/CycleNet d807e51 | `--cycle`（例如每小時資料 24）、`--model_type linear/mlp` | 週期索引改由資料載入器附在時間標記最後一欄（`add_cycle_index`），模型再換算成作者傳入的值，數值相同 |
| TQNet | ICML 2025，ACAT-SCUT/TQNet 15e19cb | `--cycle`；`seq_len` 要能被 4 整除 | 同 CycleNet |
| SparseTSF | ICML 2024，lss-1138/SparseTSF 956823c | `--period_len`；`seq_len`、`pred_len` 要是它的倍數 | 無 |
| FITS | ICLR 2024，VEWOXIC/FITS d040bb0 | `--base_T`、`--H_order` 或 `--cut_freq` | 只移植 train_mode 1（只對預測段算損失，作者 `*_best.sh` 用的設定）；`cut_freq` 超過頻譜長度時截斷（原程式會出錯） |
| TimeBase | ICML 2025，hqh0728/TimeBase 369b330 | `--period_len`、`--basis_num`、`--orthogonal_weight` | 正交損失放在 `model.aux_loss`，由訓練迴圈加上 |
| SOFTS | NeurIPS 2024，Secilia-Cxy/SOFTS f5d35fd | `--d_core` | 直接用 TSLib 的嵌入與 encoder（與作者 repo 的副本相同）；標準化不再原地修改輸入 |
| xPatch | AAAI 2025，stitsyuk/xPatch d12eeca | `--ma_type`、`--xp_alpha`、`--xp_beta`；訓練用 `--loss MAE --loss_weight arctan --lradj sigmoid` | EMA/DEMA 不再寫死 CUDA；RevIN 用 TSLib 的 `Normalize`（與作者版本相同） |
| TimeKAN | ICLR 2025，huangst21/TimeKAN 3a7c366 | `--down_sampling_layers ≥ 1`、`--begin_order`；訓練用 `--lradj TST` | 無（作者 repo 本身建立在 TSLib 上） |
| TimeBridge | ICML 2025，Hank0626/TimeBridge 0f9a83f | `--period`、`--num_p`、`--ia/pd/ca_layers`；訓練用 `--loss TFMAE --vali_loss MSE` | 拿掉注意力熱圖繪圖；cointegrated attention 的通道補齊改用實際的時間標記數（原程式固定 4，只適用每小時資料） |
| DUET | KDD 2025，decisionintelligence/DUET dcc6e67 | `--num_experts`、`--duet_k`、`--CI`；TFB 用 `--loss Huber` 或 MAE | 專家負載平衡損失放在 `model.aux_loss`；RevIN、series_decomp 用 TSLib 版本（相同） |

共用流程的新增（`exp/exp_long_term_forecasting.py`、`utils/tools.py`、`run.py`）：`--loss Huber/TFMAE`、`--loss_weight arctan`、`--vali_loss`（驗證與 early stopping 另用一種損失）、`--lradj sigmoid` 與 `TST`（每個 batch 更新的 one-cycle，`--pct_start`）、模型的 `aux_loss` 屬性。未知的 `--lradj` 現在會直接報錯，以前是在第一個 epoch 結束時才出現 NameError。

**論文對照**（2026-12-19，ETTh1 預測 96 步，單一 seed，[paper_checks.md](paper_checks.md)）：九個模型都跑完，MSE 和論文的差距如下。
- CycleNet +0.001、TQNet +0.006、SparseTSF −0.000、FITS +0.000、SOFTS +0.001、xPatch −0.006、TimeKAN +0.010、TimeBridge +0.002。
- 差最多的是 TimeBase（+0.020 / +0.002，論文 0.349）。只跑一次，MAE 幾乎相同，暫不視為移植問題。
- DUET 不在對照內（見下）。

限制：
- 只支援長期與短期預測。
- DUET 的論文數字來自 TFB 的評測協定：整份檔案 6:2:2 切分、滾動評測、搜尋過的回看長度，和 TSLib 的協定不同，所以沒有放進論文對照。
- 沒有直接執行作者 repo 的程式做數值比對（只做逐行對照與單元測試）。

## 任務支援及限制

[跨任務測試](../tests/test_model_tasks.py)檢查輸出形狀、有限值與反向傳播。以下記錄目前封裝的限制。

- Koopa 和 PAttn 僅測長期預測。FreTS、Mamba、MambaSimple、MultiPatchFormer、SCINet、TSMixer、TemporalFusionTransformer、TimeXer 和 WPMixer 限預測任務。TiDE 另支援填補。這些模型未提供分類及異常偵測頭。
- KANAD 用於異常偵測，MambaSingleLayer 用於分類。七個預訓練封裝僅驗證零樣本預測。
- Mamba 與 MambaSimple 要求輸入至少和預測一樣長。SegRNN 的分段長度須同時整除輸入與輸出，M4 Weekly 可設為 13。MultiPatchFormer 的四種切片數量須相同，八段解碼要求預測長度能被 8 整除，因此 M4 測試採 Hourly 96→48。
- TFT 的 M4 輸入沒有日曆資訊，將已知時間特徵的嵌入設為零。TimeMixer 分類頭採聯合通道嵌入。TimesNet 和 MSGNet 在常數輸入時也會排除零頻率。
