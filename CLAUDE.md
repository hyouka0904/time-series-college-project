# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fork of [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) (TSLib), used for a college project: does putting a DWT (or a learnable CNN filter bank) in front of a forecasting backbone help, and how much of the gain is just instance normalisation? `HANDOFF.md` has the experiment task list and its current status; `README.md` (Chinese) has the environment notes.

## Working rules

- Reply to the user in Traditional Chinese.
- Upstream is the `upstream` remote (`thuml/Time-Series-Library`, branch `main`). Keep project changes small and separate from upstream code so merges stay easy.
- Keep `HANDOFF.md` current: task status, results, open decisions.
- Old results in the 114 上 report came from the DWT wrapper before its bug fixes (see `HANDOFF.md`); do not mix them with new runs.

## Commands

```bash
pip install -r requirements.txt            # PyTorch itself: see README (cu132 build for RTX 50xx)
pip install -r requirements-tsfm.txt       # only for upstream zero-shot TSFMs (Chronos, TimesFM, ...)

python tests/test_multires.py              # DWT/CNN wrapper tests, CPU, ~1 min
python tests/test_run_script.py            # script launcher parsing
python -m pytest tests/test_multires.py -k cnn   # one test / a subset

# one run (add --no_use_gpu on a machine without CUDA)
python -u run.py --task_name long_term_forecast --is_training 1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --data ETTh1 --features M \
  --model_id ETTh1_96_96_DLinear_dwt_s2021 --model DWT --backbone_model DLinear \
  --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --itr 1

python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --dry_run   # list the experiment matrix
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going
python scripts/dwt_vs_cnn/collect_results.py                    # -> results_dwt_vs_cnn/

# upstream example scripts: list / filter / override without editing the .sh files
python scripts/run_script.py scripts/long_term_forecast/ETT_script --list
python scripts/run_script.py scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh --pred_len 96 --set train_epochs=1 --dry_run
```

No linter or CI is configured. Datasets go in `./dataset/` (not in git; download links in README).

## Architecture

Flow: `run.py` parses every argument (one flat argparse namespace shared by all models) → picks an `Exp_*` class by `--task_name` → `exp/exp_basic.py` builds the model → `data_provider/data_factory.py` maps `--data` to a Dataset class (`ETTh1`/`ETTm1`/... or `custom` for any CSV with a `date` column) → train/val/test loop in the Exp class.

- **Model registry**: `exp_basic.py` scans `models/*.py` and lazy-imports by file name; `--model X` loads `models/X.py` and calls its `Model(args)`. A new model only needs a file in `models/` with a `Model` class taking `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` and returning `[B, pred_len, c_out]`. Model-specific options are added to `run.py`'s parser.
- **Outputs**: checkpoints in `./checkpoints/<setting>/`, predictions (`pred.npy`, `true.npy`, `metrics.npy`) in `./results/<setting>/`, test plots in `./test_results/<setting>/`, and one line pair per run appended to `./result_long_term_forecast.txt` in the working directory. `<setting>` is built from `model_id`, model, data and a few hyper-parameters but not from `--backbone_model` or `--seed`, so runs that differ only in those overwrite each other unless `model_id` encodes them (as `run_matrix.py` does: `<dataset>_<seq>_<pred>_<backbone>_<variant>_s<seed>`; `collect_results.py` parses that pattern).

### Project code (the DWT/CNN study)

- `models/DWT.py`: instance norm → `layers/DWT_Decomposition.py` (from WPMixer, pytorch_wavelets) splits `[B, C, L]` into cA and cD → one backbone per sub-band → IDWT → denorm. Flags: `--backbone_model`, `--wavelet`, `--dwt_level`, `--dwt_no_decomp 1` (norm-only ablation, one branch), `--mr_norm 0` (no norm).
- `models/CNN.py`: same structure with learnable stride-2 `Conv1d` / `ConvTranspose1d` filters shared across channels; `--cnn_init db2|random`, `--cnn_kernel`, `--cnn_freeze`.
- `layers/MultiRes_Branch.py`: shared `ResolutionBranch` (copies args with the sub-band `seq_len`/`pred_len`, clamps `label_len`, builds the decoder input, passes no time marks), `InstanceNorm`, and the backbone whitelist `SUPPORTED_BACKBONES`.
- Backbones differ in built-in normalisation: TSLib's `iTransformer` already normalises per instance; DLinear, TSMixer, Transformer and Autoformer do not. That is why the `norm` variant exists in every comparison.

## Gotchas

- `--use_gpu` defaults to on and `Exp_Basic` then asks for CUDA even when none exists; pass `--no_use_gpu` on CPU machines.
- The `Dockerfile` sets `PYTHONPATH=/workspace/Time-Series-Library`, but the repo is copied to `/workspace`; run from the repo root.
