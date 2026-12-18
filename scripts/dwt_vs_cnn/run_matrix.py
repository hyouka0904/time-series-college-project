#!/usr/bin/env python3
"""
Run the DWT vs CNN experiment matrix: dataset x pred_len x backbone x variant x seed.

Variants
  base        the backbone alone (TSLib default)
  plain       DWT wrapper with --dwt_no_decomp 1 --mr_norm 0: one branch, no norm, no transform.
              Differs from base only in that time marks are not passed (isolates that confound)
  norm        DWT wrapper with --dwt_no_decomp 1: instance norm + one branch, no transform
              (separates "the wrapper's normalisation" from "the wavelet")
  dwt         instance norm + db2 one-level DWT + two branches
  dwt_nonorm  DWT without the wrapper's normalisation
  cnn         instance norm + learnable two-branch filters, db2 initialisation
  cnn_rand    as cnn, random initialisation

Every run gets model_id = <dataset>_<seq>_<pred>_<backbone>_<variant>_s<seed>, which
collect_results.py parses. Runs already in result_long_term_forecast.txt are skipped.

Examples
  python scripts/dwt_vs_cnn/run_matrix.py --dry_run
  python scripts/dwt_vs_cnn/run_matrix.py --datasets ETTh1 --backbones DLinear --variants base norm dwt cnn --seeds 2021
  python scripts/dwt_vs_cnn/run_matrix.py --preset p0
  python scripts/dwt_vs_cnn/run_matrix.py --preset p0 --gpus 0 1 --per_gpu 2   # 4 runs at a time

With --gpus / --per_gpu above one slot, runs go in parallel (each pinned with CUDA_VISIBLE_DEVICES) and each
run's output goes to <log_dir>/<model_id>.log instead of the terminal.
"""
import argparse
import itertools
import os
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from artifacts import prune  # noqa: E402

DATASETS = {
    #           root, file, --data, channels, seq_len, label_len, pred_lens
    'ETTh1':    ('./dataset/ETT-small/', 'ETTh1.csv', 'ETTh1', 7, 96, 48, [96, 192, 336, 720]),
    'ETTh2':    ('./dataset/ETT-small/', 'ETTh2.csv', 'ETTh2', 7, 96, 48, [96, 192, 336, 720]),
    'ETTm1':    ('./dataset/ETT-small/', 'ETTm1.csv', 'ETTm1', 7, 96, 48, [96, 192, 336, 720]),
    'ETTm2':    ('./dataset/ETT-small/', 'ETTm2.csv', 'ETTm2', 7, 96, 48, [96, 192, 336, 720]),
    'Exchange': ('./dataset/exchange_rate/', 'exchange_rate.csv', 'custom', 8, 96, 48, [96, 192, 336, 720]),
    'Weather':  ('./dataset/weather/', 'weather.csv', 'custom', 21, 96, 48, [96, 192, 336, 720]),
    'ILI':      ('./dataset/illness/', 'national_illness.csv', 'custom', 7, 36, 18, [24, 36, 48, 60]),
    'ECL':      ('./dataset/electricity/', 'electricity.csv', 'custom', 321, 96, 48, [96, 192, 336, 720]),
    'Traffic':  ('./dataset/traffic/', 'traffic.csv', 'custom', 862, 96, 48, [96, 192, 336, 720]),
}
BACKBONES = ['DLinear', 'TSMixer', 'Transformer', 'Autoformer', 'iTransformer']
VARIANTS = {
    'base':       None,
    'plain':      ['--model', 'DWT', '--dwt_no_decomp', '1', '--mr_norm', '0'],
    'norm':       ['--model', 'DWT', '--dwt_no_decomp', '1'],
    'dwt':        ['--model', 'DWT'],
    'dwt_nonorm': ['--model', 'DWT', '--mr_norm', '0'],
    'cnn':        ['--model', 'CNN', '--cnn_init', 'db2'],
    'cnn_rand':   ['--model', 'CNN', '--cnn_init', 'random'],
}
PRESETS = {
    # P0: the minimum needed to answer "is it the wavelet or the normalisation?"
    'p0': dict(datasets=['ETTh1', 'ETTh2', 'Exchange', 'Weather', 'ILI'], backbones=BACKBONES,
               variants=['base', 'norm', 'dwt', 'cnn'], seeds=[2021, 2022, 2023]),
    # P1: the remaining ETT sets and the extra ablations
    'p1': dict(datasets=['ETTm1', 'ETTm2'], backbones=BACKBONES,
               variants=['base', 'norm', 'dwt', 'cnn'], seeds=[2021, 2022, 2023]),
    'p1_ablation': dict(datasets=['ETTh1', 'ETTh2', 'Exchange', 'Weather', 'ILI'], backbones=BACKBONES,
                        variants=['plain', 'dwt_nonorm', 'cnn_rand'], seeds=[2021, 2022, 2023]),
}


def done_ids(result_file):
    if not os.path.exists(result_file):
        return set()
    with open(result_file, encoding='utf-8', errors='ignore') as f:
        return {line.strip() for line in f if line.startswith('long_term_forecast_')}


PROB_TAGS = {'quantile': 'pq', 'gaussian': 'pg', 'student_t': 'pt'}  # same tags as the GUI (gui/runs.py:tag)


def is_done(model_id, finished):
    """Whether the result file has `model_id`. A tagged id (`<id>_cfg-...`, e.g. --prob_head or the GUI) starts with
    the plain one, so it must not count as the plain run."""
    prefix = f'long_term_forecast_{model_id}_'
    return any(s.startswith(prefix) and not s[len(prefix):].startswith('cfg-') for s in finished)


def build_cmd(ds, pl, bb, var, seed, a):
    root, file, data, ch, sl, ll, _ = DATASETS[ds]
    prob = getattr(a, 'prob_head', None)
    model_id = f'{ds}_{sl}_{pl}_{bb}_{var}_s{seed}' + (f'_cfg-{PROB_TAGS[prob]}' if prob else '')
    cmd = [sys.executable, '-u', 'run.py', '--task_name', 'long_term_forecast', '--is_training', '1',
           '--root_path', root, '--data_path', file, '--data', data, '--features', 'M',
           '--model_id', model_id, '--seq_len', str(sl), '--label_len', str(ll), '--pred_len', str(pl),
           '--enc_in', str(ch), '--dec_in', str(ch), '--c_out', str(ch),
           '--e_layers', '2', '--d_layers', '1', '--factor', '3',
           '--batch_size', str(a.batch_size), '--train_epochs', str(a.train_epochs),
           '--patience', str(a.patience), '--learning_rate', str(a.learning_rate),
           '--seed', str(seed), '--des', 'Exp', '--itr', '1', '--num_workers', str(a.num_workers)]
    extra = VARIANTS[var]
    cmd += ['--model', bb] if extra is None else extra + ['--backbone_model', bb]
    if prob:  # wrap the whole model in models/Prob.py's distribution head
        i = cmd.index('--model') + 1
        cmd[i:i + 1] = ['Prob', '--prob_model', cmd[i], '--prob_head', prob]
    if a.no_gpu:
        cmd.append('--no_use_gpu')
    return model_id, cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preset', choices=sorted(PRESETS))
    p.add_argument('--datasets', nargs='+', default=['ETTh1'])
    p.add_argument('--backbones', nargs='+', default=BACKBONES)
    p.add_argument('--variants', nargs='+', default=['base', 'norm', 'dwt', 'cnn'], choices=list(VARIANTS))
    p.add_argument('--pred_lens', nargs='+', type=int, help='default: the dataset standard four')
    p.add_argument('--seeds', nargs='+', type=int, default=[2021])
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--train_epochs', type=int, default=10)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--no_gpu', action='store_true')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--keep_going', action='store_true', help='continue after a failed run')
    p.add_argument('--result_file', default='result_long_term_forecast.txt')
    p.add_argument('--prob_head', choices=sorted(PROB_TAGS),
                   help='probabilistic forecasts (models/Prob.py); model_id gets _cfg-pq / pg / pt')
    p.add_argument('--gpus', nargs='+', type=int, help='GPUs to spread runs over (default: whatever run.py picks)')
    p.add_argument('--per_gpu', type=int, default=1, help='runs at the same time on each GPU (CPU processes with --no_gpu)')
    p.add_argument('--log_dir', default='logs/run_matrix', help='per-run logs when running in parallel')
    p.add_argument('--keep_artifacts', action='store_true',
                   help='keep checkpoints/ and pred/true.npy of finished runs (deleted by default to save disk)')
    a = p.parse_args()
    if a.preset:
        for k, v in PRESETS[a.preset].items():
            setattr(a, k, v)
    if a.per_gpu < 1:
        p.error('--per_gpu must be at least 1')

    finished = done_ids(a.result_file)
    jobs = []
    for ds, bb, var, seed in itertools.product(a.datasets, a.backbones, a.variants, a.seeds):
        for pl in (a.pred_lens or DATASETS[ds][6]):
            model_id, cmd = build_cmd(ds, pl, bb, var, seed, a)
            if is_done(model_id, finished):
                continue
            jobs.append((model_id, cmd))

    slots = [g for g in a.gpus for _ in range(a.per_gpu)] if a.gpus else [None] * a.per_gpu
    print(f'{len(jobs)} runs to do' + (f' on {len(slots)} slots' if len(slots) > 1 else ''))
    if a.dry_run:
        for i, (model_id, cmd) in enumerate(jobs, 1):
            print(f'[{i}/{len(jobs)}] {model_id}\n  ' + ' '.join(cmd))
        return
    failed = run_all(jobs, slots, a)
    if failed:
        print('failed runs:\n  ' + '\n  '.join(failed))
        if not a.keep_going:
            sys.exit(1)


def run_all(jobs, slots, a):
    """Run `jobs` over `slots` (GPU index or None each). Returns the failed model_ids; without --keep_going
    no new run starts after the first failure."""
    free, failed, lock, stop = queue.Queue(), [], threading.Lock(), threading.Event()
    for dev in slots:
        free.put(dev)
    parallel = len(slots) > 1
    if parallel:
        os.makedirs(a.log_dir, exist_ok=True)

    def one(i, model_id, cmd):
        if stop.is_set():
            return
        dev = free.get()
        try:
            if stop.is_set():
                return
            env = dict(os.environ)
            if dev is not None:
                env['CUDA_VISIBLE_DEVICES'] = str(dev)
            where = '' if dev is None else f' (GPU {dev})'
            print(f'[{i}/{len(jobs)}] {model_id}{where}', flush=True)
            if parallel:
                with open(os.path.join(a.log_dir, model_id + '.log'), 'w') as log:
                    code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            else:
                code = subprocess.run(cmd, env=env).returncode
            if code == 0 and not a.keep_artifacts:
                prune(cmd)
            if code:
                with lock:
                    failed.append(model_id)
                print(f'failed: {model_id} (exit {code})', flush=True)
                if not a.keep_going:
                    stop.set()
        finally:
            free.put(dev)

    with ThreadPoolExecutor(max_workers=len(slots)) as ex:
        for f in [ex.submit(one, i, m, c) for i, (m, c) in enumerate(jobs, 1)]:
            f.result()
    return failed


if __name__ == '__main__':
    main()
