# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fork of [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) (TSLib), used for a college project: does putting a DWT (or a learnable CNN filter bank) in front of a forecasting backbone help, and how much of the gain is just instance normalisation? `HANDOFF.md` has the experiment task list and its current status; `README.md` (Chinese) has the environment notes. `doc/model_audit.md` (bug fixes and paper comparison for every upstream model), `doc/reproduction.md` + `doc/scores.csv` (local scores vs papers) and `doc/replay_guide.md` (how those were produced) cover the upstream models.

## Working rules

- Developer docs live in `doc/dev/`: `doc/dev/README.md` lists every feature with a one-line summary and links to its own doc (files, how it works, what to change together, tests, limits). Read the feature's doc before changing it, and update that doc (and the index, for a new feature) in the same commit. Docs describe the current code; status and results go only in `HANDOFF.md`.
- Before saying whether a task is done, check `HANDOFF.md` instead of relying on memory.

- Reply to the user in Traditional Chinese.
- Upstream is the `upstream` remote (`thuml/Time-Series-Library`, branch `main`). Keep project changes small and separate from upstream code so merges stay easy.
- Old results in the 114 上 report came from the DWT wrapper before its bug fixes (see `HANDOFF.md`); do not mix them with new runs.

## Git Commit Guidelines

### Format
Follow Conventional Commits 1.0.0: `<type>(<scope>): <description>` (scope optional).

Types: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert.

### Message rules
- Write in English, imperative mood, lowercase type and scope.
- Subject ≤ 72 chars, no trailing period.
- Describe the actual change, not the task request. Avoid vague subjects like "update" or "fix bug".
- Add a body when the motivation or details are not obvious. Separate subject, body, and footer with blank lines.
- Mark breaking changes with `!` and a `BREAKING CHANGE:` footer.
- Never fabricate issue references or test results.

### Workflow
- Check `git status` and `git diff` before staging; review staged changes before committing.
- One logical change per commit; split unrelated changes.
- Never commit unrelated user modifications, secrets, credentials, or temp files.
- Run relevant tests before committing. Never bypass Git hooks.
- Never amend, rebase, or force-push without explicit permission.
- Pushing to a remote is allowed directly on working branches (feature/topic branches). Never push directly to main, master, or other default/protected branches without explicit permission.

### This repo
- Scopes in use: `models`, `scripts`, `gui`, `data`, `handoff`, `claude`. Claude's working branch is `claude`.
- End with the attribution trailers the session gives (`Co-Authored-By: ...`, `Claude-Session: ...`).
- Never commit `checkpoints/`, `results/`, `test_results/` or datasets; result files are committed only in HANDOFF T8.

## Handoff Notes

Continuously keep handoff information up to date in `HANDOFF.md`.

Include:
- Task goal
- Completed items
- Unfinished items
- Key decisions
- Test commands and results
- Next steps

Update it after each major milestone is completed, not only at the end of the task.

## Commands

```bash
pip install -r requirements.txt            # PyTorch itself: see README (cu132 build for RTX 50xx)
pip install -r requirements-tsfm.txt       # only for upstream zero-shot TSFMs (Chronos, TimesFM, ...)
# Moirai / Sundial / TimeMoE need older torch, numpy, transformers: separate venv .venv/moirai with requirements-moirai.txt

python tests/test_multires.py              # DWT/CNN wrapper tests, CPU, ~1 min
python tests/test_run_script.py            # script launcher parsing
python -m pytest tests/test_gui.py tests/test_gui_browser.py   # GUI backend + browser (needs playwright)
python -m pytest tests/test_graph_spec.py tests/test_graph.py   # graph specs (no torch) / Graph model
python -m pytest tests/test_multires.py -k cnn   # one test / a subset
python -m pytest tests/test_paper_models.py tests/test_model_tasks.py   # model equations; every task head forward/backward (CPU)
python -m pytest tests/test_prob.py                                      # probabilistic head (models/Prob.py)
python -m pytest tests/test_collect.py tests/test_score_replays.py tests/test_run_matrix.py tests/test_data_traits.py   # parsers, parallel runner, traits
python -m pytest -q tests                  # everything; TSLIB_REAL_GUI=1 also runs test_gui_real.py (real DLinear run via the GUI, needs ETTh1 + GPU)
# PW_CHROMIUM=/usr/bin/google-chrome uses the system Chrome for the browser tests instead of playwright's chromium

python gui/server.py --open                # GUI at http://127.0.0.1:8765 (--fake: simulated runs)

# one run (add --no_use_gpu on a machine without CUDA)
python -u run.py --task_name long_term_forecast --is_training 1 \
  --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --data ETTh1 --features M \
  --model_id ETTh1_96_96_DLinear_dwt_s2021 --model DWT --backbone_model DLinear \
  --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --dec_in 7 --c_out 7 --itr 1

python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --dry_run   # list the experiment matrix
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --keep_going
python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --gpus 0 1 --per_gpu 2   # 4 runs at a time, logs in logs/run_matrix/
python scripts/run_experiment.py exp.tsgui.json [--dry_run]       # replay a GUI export (匯出) without the GUI
python scripts/data_traits.py                                    # dataset characteristics -> results_dwt_vs_cnn/traits.csv
python scripts/baselines.py [--datasets ETTh1]                   # Naive / SNaive / Mean on TSLib's test windows -> result file
python scripts/dwt_vs_cnn/collect_results.py                    # -> results_dwt_vs_cnn/ (adds rel_mse vs SNaive)

# upstream example scripts: list / filter / override without editing the .sh files
python scripts/run_script.py scripts/long_term_forecast/ETT_script --list
python scripts/run_script.py scripts/long_term_forecast/ETT_script/DLinear_ETTh1.sh --pred_len 96 --set train_epochs=1 --dry_run

# upstream paper replays (doc/replay_guide.md); data and weights pinned by SHA-256 in scripts/replay_data.json, weights.json
python scripts/fetch_replay.py [--weights] [--verify-only]
python scripts/reproduce.py --only <task|model>     # one benchmark per upstream task, logs under results/replay
python scripts/score_replays.py                     # results/ -> doc/reproduction.md, doc/scores.csv
python scripts/paper_checks.py [--cases <prefix>] [--summary]   # extra paper checks -> results/paper_checks/, doc/paper_checks.md
```

CI: `.github/workflows/gui.yml` runs the GUI and graph-spec tests only (no linter, no model tests in CI). Datasets go in `./dataset/` (not in git; download links in README).

## Architecture

A summary; each part has its own doc in `doc/dev/` with the details.

Flow: `run.py` parses every argument (one flat argparse namespace shared by all models) → picks an `Exp_*` class by `--task_name` → `exp/exp_basic.py` builds the model → `data_provider/data_factory.py` maps `--data` to a Dataset class (`ETTh1`/`ETTm1`/... or `custom` for any CSV with a `date` column) → train/val/test loop in the Exp class.

- **Model registry**: `exp_basic.py` scans `models/*.py` and lazy-imports by file name; `--model X` loads `models/X.py` and calls its `Model(args)`. A new model only needs a file in `models/` with a `Model` class taking `forward(x_enc, x_mark_enc, x_dec, x_mark_dec)` and returning `[B, pred_len, c_out]`. Model-specific options are added to `run.py`'s parser.
- **Outputs**: checkpoints in `./checkpoints/<setting>/`, predictions (`pred.npy`, `true.npy`, `metrics.npy`) in `./results/<setting>/`, test plots in `./test_results/<setting>/`, and one line pair per run appended to `./result_long_term_forecast.txt` in the working directory. `<setting>` is built from `model_id`, model, data and a few hyper-parameters but not from `--backbone_model` or `--seed`, so runs that differ only in those overwrite each other unless `model_id` encodes them (as `run_matrix.py` does: `<dataset>_<seq>_<pred>_<backbone>_<variant>_s<seed>`; `collect_results.py` parses that pattern).

### Project code (the DWT/CNN study)

- `models/DWT.py`: instance norm → `layers/DWT_Decomposition.py` (from WPMixer, pytorch_wavelets) splits `[B, C, L]` into cA and cD → one backbone per sub-band → IDWT → denorm. Flags: `--backbone_model`, `--wavelet`, `--dwt_level`, `--dwt_no_decomp 1` (norm-only ablation, one branch), `--mr_norm 0` (no norm).
- `models/CNN.py`: same structure with learnable stride-2 `Conv1d` / `ConvTranspose1d` filters shared across channels; `--cnn_init db2|random`, `--cnn_kernel`, `--cnn_freeze`.
- `layers/MultiRes_Branch.py`: shared `ResolutionBranch` (copies args with the sub-band `seq_len`/`pred_len`, clamps `label_len`, builds the decoder input, passes no time marks), `InstanceNorm`, and the backbone whitelist `SUPPORTED_BACKBONES`.
- Backbones differ in built-in normalisation: `iTransformer` and TSMixer (RevIN, `--use_norm 1`) already normalise per instance; DLinear, Transformer and Autoformer do not. That is why the `norm` variant exists in every comparison.
- Behind the CNN wrapper the backbone input requires grad, so a backbone must not modify `x_enc` in place (`x_enc /= stdev` broke backward; fixed in iTransformer, PatchTST, TimeMixer). `tests/test_multires.py::test_backward` runs every backbone through both wrappers.
- `scripts/dataset_table.py` is the one dataset table (`spec(name)`, `table()`): built-ins from `run_matrix.DATASETS` plus CSVs uploaded through the GUI into `dataset/user/` (`index.json`; tests point `USER_DIR` at a temp folder). User datasets run as `--data custom` with `--target`/`--freq`. Don't name a module `datasets` under `scripts/`: it would shadow HuggingFace `datasets`, which `data_loader.py` imports.
- `scripts/baselines.py` scores Naive / SNaive / Mean with the real test Dataset (same windows and scaling as run.py) and writes them as `<ds>_<seq>_<pred>_<Method>_base_s0`; `collect_results.add_relative` divides by SNaive. The GUI shows them in 結果比較 (相對 SNaive; `GET /api/compare` averages only runs matched on dataset, seq_len, pred_len and seed, never each side over its own horizons) and queues them as a scheduler job (`Scheduler.add_baselines`).
- `scripts/data_traits.py` (numpy/pandas only, no statsmodels: own classical decomposition and ADF with MacKinnon p-values, checked against the critical values in `tests/test_data_traits.py`) feeds the GUI 資料特性 tab (`GET /api/traits`, cached in `gui_state/traits/`) and `collect_results.trait_lines`. The demo-mode numbers (`TRD` in the page) are a pasted run of the script.
- `models/Prob.py` (`--model Prob --prob_model <any model> --prob_head quantile|gaussian|student_t`) wraps a point model in a distribution head. forward() still returns the point forecast; the long-term loop uses the model's `prob_loss(y, f_dim)` instead of MSE when it exists (also for early stopping unless `--vali_loss`), and the test loop streams `quantiles()` into CRPS / coverage / width (appended to the metric line as `crps:, cov80:, width80:`) and saves `q_lo.npy`/`q_hi.npy`. The GUI trainer's 預測型式 and `run_matrix.py --prob_head` add tag `p<q|g|t>`. Gaussian uses beta-NLL and an absolute sigma floor; the plain NLL diverged on ETTh1.
- GUI export format `tsgui-experiment` v1 (`EXP_FORMAT` in the page, `scripts/run_experiment.py`): graph + `cfg` + dataset info + preview commands. `cfg` always goes back through `runs.normalize`; bump the version in both places if the layout changes.
- `run_matrix.py` and `paper_checks.py` delete a finished run's checkpoint and `pred.npy`/`true.npy` (`scripts/artifacts.py`; `--keep_artifacts` keeps them). Rerunning the same `run_matrix.py` command only runs what is missing from `result_long_term_forecast.txt`, which is how failed runs are retried. `--preset` overwrites `--datasets`/`--seeds`/... given on the command line.

### GUI (`gui/`)

- `gui/static/index.html` is one self-contained page (node editor, shape checks, scheduler, results/wavelet/forecast tabs). Opened as a file or without the backend it runs in demo mode with simulated data; served by `gui/server.py` it uses the API.
- The page sends `cfg` with the whole graph. `gui/runs.py:normalize` validates every field; the structure comes from `layers/graph_spec.py` (pure Python: `clean` → spec of the nodes feeding the trainer, `check` shape inference for every pred_len, `standard` matches the fixed wrappers). Matching graphs run as `--model DWT/CNN/<backbone>` with `run_matrix.py` naming; others run as `--model Graph --graph_spec gui_state/graphs/<sha1>.json` (variant `graph`, tag `g<hash8>`). Non-default settings add `_cfg-<tag>` after the seed, which `collect_results.py` reports as variant `<variant>+<tag>`. Never pass browser strings to the command line unchecked.
- Shape rules exist twice: `layers/graph_spec.py` and the `T` catalogue in the page. Change both; `tests/test_gui_browser.py::test_page_and_server_agree_on_shapes` compares them.
- `models/Graph.py` builds one module per spec node (backbones through `ResolutionBranch` with their own channel count, d_model, e_layers; idwt/icnn reuse their partner's wavelet / filter bank; denorm uses the nearest open norm and the channels a chsel kept) and does a dummy forward at init. `tests/test_graph.py` checks it reproduces `models/DWT.py` exactly on the standard graph.
- `gui/scheduler.py` runs one process per slot (`per_gpu` on each GPU in `gpus`, pinned with `CUDA_VISIBLE_DEVICES`; CPU processes when `gpus` is empty; default every visible GPU × 1; `server.py --gpus 0,1 --per_gpu 2` or `POST /api/slots`), parses TSLib's stdout for progress, keeps state (jobs and slot setting) in `gui_state/jobs.json` and logs in `gui_state/logs/`. Running runs live in `Scheduler.active` (slot → process, job, run). A model_id that is already running is not started in a second slot (same checkpoint folder). `exp_basic._acquire_device` only sets `CUDA_VISIBLE_DEVICES` from `--gpu` when it is not set already, so the pinning survives. Shrinking the slots never kills a run. There is no global pause (removed: SIGSTOP only worked on POSIX); pausing a job stops all its running runs, which restart from scratch on resume. `run_matrix.py --gpus 0 1 --per_gpu N` does the same headless (per-run logs in `logs/run_matrix/`). `gui/fake_run.py` stands in for run.py in `--fake` mode and in tests.
- First-run tour (`TOUR` in the page): shown once, skip/finish stored in localStorage `tsgui-tour`, `?tour=1` forces it, `?tour=0` suppresses it, the 導覽 button replays it. Browser tests set the key unless they pass `tour=True`, and point `runs.RESULT_FILE` at a temp file so the repo's real results don't leak into the fake backend.
- The server binds 127.0.0.1, checks the Host header and only accepts JSON POSTs; keep it that way (it starts processes).

## Gotchas

- `run.py`'s parser is `build_parser()` (tests import it). `--num_workers` defaults to 10; `run_matrix.py` passes 4, `reproduce.py` 0, `gui/runs.py:build_runs` none yet (HANDOFF G2).
- TSMixer now applies RevIN by default (`--use_norm 1`, paper setting), so its `base` variant is already normalised; old reports' TSMixer baseline was not. Checkpoints from before the audit fixes (TSMixer, FreTS, FEDformer, Koopa, TimeFilter, ...) must be retrained.
- Local machine: GTX 1660 Ti, 6 GiB. Large batches OOM (WPMixer ran at 64 instead of 256; Autoformer at pred_len 720 does not fit batch 32 even on an empty card, FEDformer-w neither when anything else holds GPU memory); the HANDOFF rule is to change batch size for every variant of a comparison together.
- Models ported from their authors' code (CycleNet, TQNet, SparseTSF, FITS, TimeBase, SOFTS, xPatch, TimeKAN, TimeBridge, DUET; `doc/model_audit.md` section 5): CycleNet/TQNet need `--cycle`, and `data_provider/data_loader.py:add_cycle_index` then appends the cycle position as a last time-mark column for those two models only. An extra training loss goes in the model's `aux_loss` attribute (set only in train mode); the long-term loop adds it. FITS returns `seq_len + pred_len` steps (the loop keeps the last `pred_len`).
- Paper-faithful defaults with an opt-out flag: PatchTST `--patchtst_paper`, WPMixer `--wp_revin`, TSMixer `--use_norm`; FEDformer-w needs `--fed_version Wavelets`. See `doc/model_audit.md` section 4.
- `--use_gpu` defaults to on and `Exp_Basic` then asks for CUDA even when none exists; pass `--no_use_gpu` on CPU machines.
- The `Dockerfile` sets `PYTHONPATH=/workspace/Time-Series-Library`, but the repo is copied to `/workspace`; run from the repo root.
