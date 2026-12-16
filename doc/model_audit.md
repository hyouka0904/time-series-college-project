# 模型與元件審查（2026-12-16）

範圍：`models/` 全部 44 個檔案與 `layers/` 共用元件。論文連結取自上游 README。

**論文對照的狀態：未完成。** 這個雲端環境讀不到論文：WebFetch 解析不到 arxiv.org／openreview.net，直接下載 PDF 的請求也被權限擋下。下表「論文對照」一欄只有標「依記憶」的幾項，那是我對該論文的記憶，**還沒有和原文核對**。其餘欄位是實際跑程式驗證過的結果。

## 一、已修正的 bug（commit 1aa7eb1）

| 位置 | 問題 | 影響 |
|---|---|---|
| `layers/Pyraformer_EncDec.py` | `DataEmbedding(enc_in, d_model, dropout)` 把 dropout 傳進第三個參數 `embed_type`。時間特徵（timeF，-0.5～0.5 的浮點數）被轉成整數索引，全部變成 0 | Pyraformer 的時間嵌入一直是常數，等於沒用時間特徵 |
| `layers/SelfAttention_Family.py` ProbAttention | 回傳 `[B, H, L, D]`，但 `AttentionLayer` 用 `view(B, L, -1)` 當成 `[B, L, H, D]`，把 head 和時間步交錯打亂 | Informer 的注意力輸出在時間軸上錯位。參考實作只在 decoder self-attention 刻意 mix，encoder 不 mix；現在統一成不 mix |
| 同上 `_prob_QK` | `.squeeze()` 沒指定維度，B 或 H 為 1 時會一起被壓掉 | `n_heads=1` 時形狀錯誤 |
| `models/TimeMixer.py` | `run.py` 預設不降採樣（`down_sampling_layers=0`、method None）時直接崩潰；多尺度混合本來就需要至少兩個尺度 | 改成建構時就報錯，並說明需要的參數（論文設定 3 層、window 2、avg） |
| `models/TSMixer.py` | 依記憶：論文在模型外包 RevIN，TSLib 版本沒有 | 加上 RevIN（`--use_norm`，預設開；`--use_norm 0` 回到舊行為）。**這會改變專題的 TSMixer baseline**，見 HANDOFF |

## 二、全模型執行檢查

用 `run.py` 的預設參數（d_model 32、seq 96、pred 96、7 通道），batch 4 和 batch 1 各做一次前向傳播，檢查輸出形狀 `[B, 96, 7]` 和數值有限。

| 結果 | 模型 |
|---|---|
| 通過 | Autoformer, Crossformer, DLinear, FEDformer, FiLM, FreTS, Informer, LightTS, MSGNet, MambaSimple, MultiPatchFormer, Nonstationary_Transformer, PAttn, PatchTST, Pyraformer, Reformer, SegRNN, TSMixer, TiDE, TimeFilter, TimesNet, Transformer, WPMixer, iTransformer |
| 通過，但有參數限制 | ETSformer（`e_layers` 必須等於 `d_layers`）；MICN（`label_len` 必須等於 `seq_len`，TSLib 腳本都這樣設）；TimeMixer（需要降採樣參數，見上）；SCINet（輸出 `seq_len+pred_len`，由 Exp 取最後 `pred_len`，屬設計） |
| 這裡無法檢查 | Koopa（建構時要讀訓練資料算頻譜；本機沒有資料時會從 huggingface.co 下載，被網路擋）；TemporalFusionTransformer（只支援 `datatype_dict` 裡有定義的資料集，`--data custom` 會 KeyError）；Mamba、MambaSingleLayer（需要 `mamba_ssm`，只有 CUDA）；KANAD（異常偵測）；Chronos, Chronos2, TiRex, Sundial, TimeMoE, Moirai, TimesFM（要下載預訓練權重） |

## 三、逐模型清單

「論文對照」：⬜ 未對照；記憶 = 依記憶、待核對。

| 模型 | 論文 | 執行 | 論文對照 | 備註 |
|---|---|---|---|---|
| Transformer | NeurIPS 2017 | ✅ | ⬜ | |
| Informer | AAAI 2021, arXiv 2012.07436 | ✅ 已修 | 記憶：decoder self-attention 的 mix | 見第一節 |
| Autoformer | NeurIPS 2021, arXiv 2106.13008 | ✅ | ⬜ | `factor` 決定 top-k = factor·log L；run.py 預設 1，官方腳本用 3 |
| FEDformer | ICML 2022, arXiv 2201.12740 | ✅ | ⬜ | 只有 Fourier 版本，modes 隨機選取 |
| Reformer | ICLR 2020, arXiv 2001.04451 | ✅ | ⬜ | 用 reformer-pytorch 的 LSH attention |
| Pyraformer | ICLR 2022, openreview 0EXmFzUn5I | ✅ 已修 | ⬜ | |
| ETSformer | arXiv 2202.01381 | ✅ 限制 | ⬜ | |
| Non-stationary Transformer | NeurIPS 2022, arXiv 2205.14415 | ✅ | ⬜ | tau、delta 由原始序列和 std/mean 學出，結構與論文描述一致（依記憶） |
| Crossformer | ICLR 2023, openreview vSVLM2j9eie | ✅ | ⬜ | |
| PatchTST | ICLR 2023, arXiv 2211.14730 | ✅ | ⬜ | |
| iTransformer | ICLR 2024, arXiv 2310.06625 | ✅ | ⬜ | 內建 instance norm，與 DWT 包裝重疊 |
| TimeXer | NeurIPS 2024, arXiv 2402.19072 | ✅ | ⬜ | |
| DLinear | AAAI 2023, arXiv 2205.13504 | ✅ | ⬜ | |
| LightTS | arXiv 2207.01186 | ✅ | ⬜ | |
| TSMixer | arXiv 2303.06053 | ✅ 已改 | 記憶：RevIN、每層前的 BatchNorm、時間混合是單層 Linear(L→L) | 只補了 RevIN；BatchNorm 與時間 MLP 結構（TSLib 用 d_model 隱藏層的兩層 MLP）仍和論文不同 |
| TiDE | arXiv 2304.08424 | ✅ | ⬜ | |
| TimeMixer | ICLR 2024, arXiv 2405.14616 | ✅ 已修 | ⬜ | |
| FreTS | NeurIPS 2023, arXiv 2311.06184 | ✅ | ⬜ | |
| TimesNet | ICLR 2023, arXiv 2210.02186 | ✅ | ⬜ | |
| MICN | ICLR 2023, openreview zt53IDUR1U | ✅ 限制 | ⬜ | |
| SCINet | NeurIPS 2022, arXiv 2106.09305 | ✅ | ⬜ | |
| FiLM | NeurIPS 2022, arXiv 2205.08897 | ✅ | ⬜ | |
| SegRNN | arXiv 2308.11200 | ✅ | ⬜ | 用最後一個值做正規化 |
| Koopa | NeurIPS 2023, arXiv 2305.18803 | 無法檢查 | ⬜ | |
| TFT | arXiv 1912.09363 | 無法檢查 | ⬜ | 不支援 custom 資料集 |
| Mamba / MambaSimple | arXiv 2312.00752 | MambaSimple ✅ | ⬜ | |
| MambaSL (MambaSingleLayer) | ICLR 2026, openreview YDl4vqQqGP | 無法檢查 | ⬜ | 分類任務 |
| PAttn | NeurIPS 2024, arXiv 2406.16964 | ✅ | ⬜ | |
| WPMixer | AAAI 2025, arXiv 2412.17176 | ✅ | ⬜ | 專題的 DWT 層來自這裡 |
| MultiPatchFormer | Sci. Rep. 2025 | ✅ | ⬜ | |
| MSGNet | AAAI 2024, arXiv 2401.00423 | ✅ | ⬜ | |
| TimeFilter | ICML 2025, arXiv 2501.13041 | ✅ | ⬜ | |
| KAN-AD | ICML 2025, arXiv 2411.00278 | 無法檢查 | ⬜ | 異常偵測 |
| Chronos / Chronos-2 / TiRex / Sundial / Time-MoE / Moirai / TimesFM | 見上游 README | 無法檢查 | ⬜ | zero-shot 包裝，需預訓練權重 |

## 四、要完成論文對照還需要

讓這個環境能讀論文（WebFetch 能解析 arxiv.org，或允許從 shell 下載 PDF），或在本地環境執行。完成後把上表的 ⬜ 改成 ✅／❌ 並附差異說明。
