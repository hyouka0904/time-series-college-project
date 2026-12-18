# 機率預測

## 用途

讓任何點預測模型多輸出一個分布，報 CRPS、80% 區間覆蓋率和寬度。做法是在點預測模型外面包一個分布頭，參考 ProbTS 的 point-model baselines；它不是 DeepAR、TimeGrad 那類原生的機率架構。

## 檔案

| 檔案 | 內容 |
|---|---|
| `models/Prob.py` | `Model`：內層模型 + 分布頭；`prob_loss()`、`quantiles()`、`aux_loss` 屬性 |
| `exp/exp_long_term_forecasting.py` | `_prob()`；訓練與驗證用 `prob_loss`；測試串流計算 CRPS / 覆蓋率 / 寬度，存 `q_lo.npy`、`q_hi.npy`、`prob_metrics.npy` |
| `run.py` | `--prob_model`、`--prob_head`、`--quantiles`、`--prob_hidden` |
| `gui/runs.py` | 訓練節點的「預測型式」→ `build_runs` 把 `--model X` 換成 `--model Prob --prob_model X --prob_head …`；`forecast()` 回傳區間 |
| `scripts/dwt_vs_cnn/run_matrix.py` | `--prob_head`，model_id 加 `_cfg-p<q|g|t>` |

## 怎麼運作

```bash
python -u run.py ... --model Prob --prob_model DWT --backbone_model DLinear --prob_head quantile
```

- 內層模型用同一組參數建立，所以 `--prob_model DWT --backbone_model DLinear` 這種組合也能用。
- 分布頭所有通道共用，讀「標準化後的輸入視窗」和點預測 μ，輸出依視窗標準差縮放：
  - `quantile`：μ 是中位數，其他分位數是 μ ± softplus 偏移的累加，所以分位數不會交叉。用 pinball loss，預設分位數 0.05、0.10、…、0.95。
  - `gaussian`：N(μ, σ)，用 β-NLL（β = 0.5）。σ 有兩個下限：相對下限（視窗標準差的 0.01 倍）和絕對下限（0.01）。一般的 NLL 在 ETTh1 上會發散。
  - `student_t`：自由度 ν > 2 的 Student-t，用 NLL。分位數用 256 個抽樣排序後內插，按通道分批抽樣，避免多通道時記憶體爆掉。
- `forward()` 仍回傳點預測（中位數或平均），所以 MSE/MAE 和所有呼叫端都不用改。早停也用 `prob_loss`，除非給了 `--vali_loss`。
- 測試時若沒有 `--inverse`，CRPS、覆蓋率和寬度都在 GPU 上算，只把區間上下界搬回 CPU。CRPS 由分位數格點的 pinball loss 近似；點預測的 CRPS 等於 MAE，所以 CRPS < MAE 代表分布有幫助。
- 結果檔第二行附加 `crps:…, cov80:…, width80:…`。排程器把它解析成 `run.crps` 和 `run.cov`，GUI 的排程表會多出 CRPS 和覆蓋率兩欄，預測檢視會畫出區間帶。

## 改動時要一起改的地方

- **新增分布**：`Prob.HEADS`、`prob_loss`、`quantiles`；`run.py` 的 `--prob_head` choices；`gui/runs.PROB_HEADS`（標籤字母）；`run_matrix.PROB_TAGS`；頁面訓練節點的 `prob` 選項和命令預覽。
- **結果檔欄位**：`gui/runs.PROB_RE`、`collect_results.PROB_RE`。

## 測試

`python -m pytest tests/test_prob.py`：三種分布頭的 forward/backward 與分位數單調、分位數層級與 MS 切片、中位數的 pinball loss 等於 MAE、平坦視窗下高斯 loss 有限、GUI 與 run_matrix 的命名、collect 解析機率欄位、`aux_loss` 轉交、Student-t 分批抽樣、拒絕 `--use_multi_gpu`。

## 已知限制

- 不支援 `--use_multi_gpu`（DataParallel）：最後一次 forward 的分布存在模組上，副本上的 forward 拿不到。要用多張卡請用排程器的執行槽或 `run_matrix.py --gpus`。
- 只接上長期預測迴圈。
