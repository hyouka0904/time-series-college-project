# 論文補充對照

`python scripts/paper_checks.py` 產生。補 [reproduction.md](reproduction.md) 沒有涵蓋的模型與設定；差值為本機減論文。單次執行（seed 2021，WPMixer 依論文用 42），除非另外註明。程式審查見 [model_audit.md](model_audit.md)。

| 模型與來源 | 預測長度 | 論文 MSE / MAE | 本機 | 差值 |
|---|---|---|---|---|
| Autoformer · ETTm2 (Autoformer 表 1 / FEDformer 表 2) | 96 | 0.255 / 0.339 | 0.226 / 0.312 | -0.029 / -0.027 |
| Autoformer · ETTm2 (Autoformer 表 1 / FEDformer 表 2) | 192 | 0.281 / 0.340 | 0.287 / 0.344 | +0.006 / +0.004 |
| Autoformer · ETTm2 (Autoformer 表 1 / FEDformer 表 2) | 336 | 0.339 / 0.372 | 0.335 / 0.369 | -0.004 / -0.003 |
| Autoformer · ETTm2 (Autoformer 表 1 / FEDformer 表 2) | 720 | 0.422 / 0.419 | 0.448 / 0.436 | +0.026 / +0.017 |
| FEDformer-f · ETTm2 (FEDformer 表 2) | 96 | 0.203 / 0.287 | 0.205 / 0.286 | +0.002 / -0.001 |
| FEDformer-f · ETTm2 (FEDformer 表 2) | 192 | 0.269 / 0.328 | 0.272 / 0.331 | +0.003 / +0.003 |
| FEDformer-f · ETTm2 (FEDformer 表 2) | 336 | 0.325 / 0.366 | 0.320 / 0.360 | -0.005 / -0.006 |
| FEDformer-f · ETTm2 (FEDformer 表 2) | 720 | 0.421 / 0.415 | 0.421 / 0.420 | +0.000 / +0.005 |
| FEDformer-w · ETTm2 (FEDformer 表 2) | 96 | 0.204 / 0.288 | failed |  |
| FEDformer-w · ETTm2 (FEDformer 表 2) | 192 | 0.316 / 0.363 | failed |  |
| FEDformer-w · ETTm2 (FEDformer 表 2) | 336 | 0.359 / 0.387 | failed |  |
| FEDformer-w · ETTm2 (FEDformer 表 2) | 720 | 0.433 / 0.432 | failed |  |
| Transformer · ETTm2 四個長度平均 (Non-stationary Transformers 表 4) | 平均 | 1.501 / 0.869 | 1.583 / 0.895 | +0.082 / +0.026 |
| Transformer · Exchange 四個長度平均 (Non-stationary Transformers 表 4) | 平均 | 1.425 / 0.915 | 1.337 / 0.881 | -0.088 / -0.034 |
| Crossformer · ETTm1 288→48，L_seg 6 (Crossformer 附錄表 6) | 48 | 0.300 / 0.352 | 0.270 / 0.342 | -0.030 / -0.010 |
| Crossformer · ETTm1 672→288，L_seg 24 (Crossformer 附錄表 6) | 288 | 0.404 / 0.427 | 0.437 / 0.467 | +0.033 / +0.040 |
| MICN-regre · ETTm2 96→96 (MICN 表 1) | 96 | 0.179 / 0.275 | 0.184 / 0.283 | +0.005 / +0.008 |
| MICN-mean · ETTm2 96→96 (MICN 表 1) | 96 | 0.203 / 0.287 | 0.205 / 0.290 | +0.002 / +0.003 |
| PatchTST/42 · ETTh1 336→96 (PatchTST 表 3) | 96 | 0.375 / 0.399 | 0.378 / 0.400 | +0.003 / +0.001 |
| WPMixer · ETTh1 512→96 (WPMixer 表 2、附錄表 7) | 96 | 0.347 / 0.383 | 0.359 / 0.390 | +0.012 / +0.007 |
| CycleNet/Linear · ETTh1 96→96 (CycleNet 表 7) | 96 | 0.378 / 0.391 | 0.379 / 0.393 | +0.001 / +0.002 |
| TQNet · ETTh1 96→96 (TQNet 表 5) | 96 | 0.371 / 0.393 | 0.377 / 0.397 | +0.006 / +0.004 |
| SparseTSF · ETTh1 720→96 (SparseTSF 表 11，修正後) | 96 | 0.362 / — | 0.362 / 0.388 | -0.000 / — |
| FITS · ETTh1 360→96 (FITS 表 1／附錄表 12) | 96 | 0.372 / — | 0.372 / 0.394 | +0.000 / — |
| TimeBase · ETTh1 720→96 (TimeBase 表 10) | 96 | 0.349 / 0.384 | 0.369 / 0.386 | +0.020 / +0.002 |
| SOFTS · ETTh1 96→96 (SOFTS 表 6) | 96 | 0.381 / 0.399 | 0.382 / 0.400 | +0.001 / +0.001 |
| xPatch · ETTh1 96→96 (xPatch 表 7，統一設定) | 96 | 0.385 / 0.390 | 0.379 / 0.390 | -0.006 / +0.000 |
| TimeKAN · ETTh1 96→96 (TimeKAN 表 1) | 96 | 0.367 / 0.395 | 0.377 / 0.393 | +0.010 / -0.002 |
| TimeBridge · ETTh1 720→96 (TimeBridge 表 9) | 96 | 0.350 / 0.389 | 0.352 / 0.390 | +0.002 / +0.001 |
