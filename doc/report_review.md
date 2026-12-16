# 114 上專題報告修正清單

對象：《小波轉換在時間序列模型中的應用與泛化研究》（Drive：`專題.docx`）。
依嚴重程度排列。標「需新結果」的項目要等 HANDOFF 的 P0 跑完才能改。

## A. 結論層級（需新結果）

1. **把改善歸因到小波之前，先排除正規化。** DWT 包裝器內建 instance norm；TSLib 的 DLinear、TSMixer、Transformer、Autoformer 沒有，iTransformer 有。
   - 改法：結果表加 `norm`（只正規化）與 `plain`（不正規化、不轉換、不傳時間特徵）兩欄；小波的貢獻是 `dwt` 對 `norm`，不是 `dwt` 對 `base`。
   - 討論段「iTransformer 幾乎沒有變動，說明小波變換沒有辦法影響 iTransformer 裡面的設計」要刪除或改寫：iTransformer 本來就有同樣的正規化，這是預期結果。
2. **統計可信度。** 每格改報 3 個 seed 的平均±標準差；「優於 baseline」改成配對比較的勝場數與 Wilcoxon p 值（`collect_results.py` 已產生）。差距小於標準差的格子不能加粗。
3. **回答緒論自己提的問題**（什麼情況分離有效）。用 `spectral_stats.py` 的細節頻段能量占比，和 `dwt` 對 `norm` 的增益做相關（collect 會輸出 Spearman ρ）。
4. **成本主張要有數據。** 結論寫「更少的運算時間」，需要 `cost_long_term_forecast.txt` 的參數量與每 epoch 秒數。注意兩個方向都可能：DLinear 的線性層隨長度相乘縮小，兩個子頻段分支的參數反而比單一模型少（合成資料實測 3,800 vs 6,984）；Transformer 類模型 d_model 固定，兩個分支大約是兩倍參數。

## B. 方法描述與實際程式不一致（可直接改）

| 報告寫 | 實際腳本 |
|---|---|
| Look-back window 固定 96 | ILI 用 36（label 18） |
| batch size 128 | 未指定 → TSLib 預設 32 |
| 早停 patience 5 | 未指定 → 預設 3 |
| epoch 10、lr 1e-4、Adam、MSE | 一致 |

二選一：照實際值改報告，或用報告的值重跑（所有變體一起改）。另外，ILI 的 pred_len 是 24/36/48/60，表 3.1 的列名已經對，但正文「四種預測長度 96/192/336/720」要註明 ILI 例外。

## C. 引用

| 位置 | 問題 | 改成 |
|---|---|---|
| 緒論「Transformer \[2\]」 | \[2\] 是 WT-ARIMA-XGBoost | \[6\] |
| 研究方法「Time Series Library \[4\]」 | \[4\] 是 DLinear | \[9\] |
| \[7\] Autoformer 作者欄 | 「M. D. T. w. A.-C. f. L.-T. S. F. Long」是標題被併進作者欄 | H. Wu, J. Xu, J. Wang, M. Long |
| \[10\] Optuna | 正文沒有用到 | 刪除，或在方法中說明用途 |
| 摘要「傳統模型(ARIMA)和機器學習模型(XGBoost)，以及 MLP 架構」 | 沒有引用 | 分別接 \[2\]、\[3\] |
| \[4\] DLinear | 已發表於 AAAI 2023 | 改成會議版本 |

## D. 用詞與寫作

- 「可解釋」：報告沒有任何解釋性分析，刪除或補上子頻段預測的視覺化（GUI 的小波視覺化面板可以產生）。
- 「嵌套」改「串接」或「包裝」：小波是放在模型前後，不是模型內部嵌套。
- 與 WPMixer 的差異要一句話寫清楚：WPMixer 有多層分解、每個解析度的 patching 與 embedding、patch mixer；本研究只保留單層 DWT 加兩分支，把核心換成既有模型。貢獻是「這個包裝對不同 backbone 的效果」，不是新架構。
- 表 3.2 標題說「優於 baseline 者以粗體表示」，但匯出的文字裡沒有粗體資訊，確認 Word 原檔有標。
