# 資料特性

## 用途

回答緒論的問題「什麼情況下分離有效」：替每個資料集算出趨勢、季節性、平穩性、漂移、高頻占比等特性，再和 dwt 對 norm 的增益算相關。做法參考 TFB 的特性擷取（Qiu et al., VLDB 2024）。

## 檔案

| 檔案 | 內容 |
|---|---|
| `scripts/data_traits.py` | `traits(name)`、`strengths()`（古典分解）、`adf()`/`adf_pvalue()`、`spectrum_stats()`、`splits()`；只用 numpy 和 pandas |
| `gui/runs.py:traits()` | 給 GUI 用，依檔案大小與修改時間快取在 `gui_state/traits/` |
| `gui/server.py` | `GET /api/traits?ds=<名稱>` |
| 頁面 `TRD`/`TRC`/`paintTraits`/`traitView` | 「資料特性」分頁；`TRD` 是示範模式用的數字（貼上的真實執行結果） |
| `scripts/dwt_vs_cnn/collect_results.py:trait_lines` | 特性和增益的 Spearman 相關 |

## 怎麼運作

```bash
python scripts/data_traits.py [--datasets ETTh1 Weather] [--out results_dwt_vs_cnn/traits.csv]
```

每個通道在**訓練段**上計算（ETT 用 12/4/4 個月，其他用 70/10/20，和 TSLib 相同），最多取 `--max_channels` 個平均分布的通道，用中位數彙整成資料集的值：

| 欄位 | 意義 |
|---|---|
| `trend` / `season` | 趨勢與季節強度：用資料集的週期做古典分解，`max(0, 1 - Var(R)/Var(T+R))`（Wang, Smith & Hyndman 2006） |
| `adf_p` / `stationary` | ADF 檢定 p 值（MacKinnon 近似）；`stationary` 是 p < 0.05 的通道比例 |
| `shift` / `scale` | 測試段相對訓練段的水準漂移（以訓練段標準差為單位）和標準差比例 |
| `hf_share` | 高於一半 Nyquist 頻率的能量占比，也就是一層 DWT 放進 cD 的部分 |
| `forecast` | 可預測性：1 − 頻譜熵 / log(頻率數)（Goerg 2013） |
| `corr` | 通道間平均的 \|Pearson 相關\| |

- 沒有 statsmodels：ADF 和 MacKinnon p 值自己實作，`tests/test_data_traits.py` 用臨界值驗證（−2.86 → 0.05、−3.43 → 0.01）。
- 算不出來的值（常數通道、太短）回傳 None，不會是 NaN，JSON 才合法。
- 每個資料集只用最後 `MAX_LEN = 20000` 點。

## 改動時要一起改的地方

- **新增特性**：`FIELDS`、`traits()`、頁面的 `TRK`（欄位順序）和 `TRC`（說明文字），然後重新產生 `TRD`（跑一次腳本把結果貼上）。
- **改週期**：`dataset_table.BUILTIN_PERIODS`（和 SNaive 共用）。

## 測試

`tests/test_data_traits.py`：ADF p 值對臨界值、ADF 區分白噪音與隨機漫步、合成資料的強度與頻譜、上傳 CSV 的特性、常數資料集回傳合法 JSON。`tests/test_gui_browser.py::test_traits_tab` 測分頁和 `/api/traits`。

## 已知限制

- 古典分解只用一個週期；多重季節性的資料只反映最短的週期。
- 只有 5–7 個資料集，Spearman 相關的 n 很小，只能當線索。
