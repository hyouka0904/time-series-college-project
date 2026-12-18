#!/usr/bin/env python3
"""Training-free baselines on TSLib's own test windows: Naive, SNaive (seasonal naive) and Mean.

  python scripts/baselines.py                         # every dataset whose file exists, its standard horizons
  python scripts/baselines.py --datasets ETTh1 ILI --features M --force

Uses the same Dataset classes, split, scaling and windows as run.py (data_provider), so the scores are directly
comparable with the trained models, and appends them to result_long_term_forecast.txt as
model_id `<dataset>_<seq_len>_<pred_len>_<Method>_base_s0`, which collect_results.py and the GUI read like any run.

  Naive   repeat the last input value
  SNaive  repeat the last seasonal cycle (period from scripts/dataset_table.py: one day below daily sampling,
          else week / year); falls back to Naive when the period is longer than seq_len (ILI: 52 > 36)
  Mean    the input window's mean

collect_results.py divides every model's MSE/MAE by SNaive's on the same dataset and horizon (relative score,
< 1 beats the baseline) and reports the geometric mean, as GIFT-Eval and the M4 OWA do.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import dataset_table  # noqa: E402

METHODS = ('Naive', 'SNaive', 'Mean')


def predict(method, x, pred_len, period):
    L = x.shape[1]
    if method == 'Mean':
        return np.repeat(x.mean(axis=1, keepdims=True), pred_len, axis=1)
    if method == 'SNaive' and period and period <= L:
        cycle = x[:, L - period:]
        reps = -(-pred_len // period)
        return np.tile(cycle, (1, reps, 1))[:, :pred_len]
    return np.repeat(x[:, -1:], pred_len, axis=1)


def test_data(name, seq_len, pred_len, features):
    """Scaled test series of `name` exactly as run.py builds it (data_x of the test Dataset)."""
    from run import build_parser
    from data_provider.data_factory import data_dict
    s = dataset_table.spec(name)
    argv = ['--task_name', 'long_term_forecast', '--is_training', '0', '--model_id', 'baseline', '--model', 'DLinear',
            '--root_path', os.path.join(ROOT, s['root']), '--data_path', s['file'], '--data', s['data'],
            '--features', features, f'--target={s["target"]}', '--seq_len', str(seq_len),
            '--label_len', str(seq_len // 2), '--pred_len', str(pred_len)]
    if s['freq']:
        argv += ['--freq', s['freq']]
    a = build_parser().parse_args(argv)
    ds = data_dict[a.data](args=a, root_path=a.root_path, data_path=a.data_path, flag='test',
                           size=[a.seq_len, a.label_len, a.pred_len], features=a.features, target=a.target,
                           timeenc=1, freq=a.freq, seasonal_patterns=a.seasonal_patterns)
    return np.asarray(ds.data_x, dtype=np.float64), len(ds)


def score(series, n, seq_len, pred_len, method, period, features, max_elems=20_000_000):
    """MSE / MAE over all n test windows; with MS only the last (target) column is scored, as in the test loop.
    Windows are scored in chunks of at most `max_elems` values (ECL / Traffic at 720 steps would need gigabytes)."""
    chunk = max(1, max_elems // ((seq_len + pred_len) * series.shape[1]))
    se = ae = count = 0.0
    for start in range(0, n, chunk):
        idx = np.arange(start, min(n, start + chunk))
        x = series[idx[:, None] + np.arange(seq_len)]
        y = series[idx[:, None] + seq_len + np.arange(pred_len)]
        p = predict(method, x, pred_len, period)
        if features == 'MS':
            p, y = p[..., -1:], y[..., -1:]
        d = p - y
        se += float((d ** 2).sum())
        ae += float(np.abs(d).sum())
        count += d.size
    return se / count, ae / count


def setting(name, seq_len, pred_len, method, data, features):
    mid = f'{name}_{seq_len}_{pred_len}_{method}_base_s0'
    return mid, f'long_term_forecast_{mid}_{method}_{data}_ft{features}_sl{seq_len}_pl{pred_len}_baseline'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', nargs='+', help='default: every built-in or user dataset whose file exists')
    p.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    p.add_argument('--pred_lens', nargs='+', type=int, help="default: the dataset's standard horizons")
    p.add_argument('--seq_len', type=int, help="default: the dataset's standard seq_len")
    p.add_argument('--features', default='M', choices=['M', 'MS'])
    p.add_argument('--result_file', default=os.path.join(ROOT, 'result_long_term_forecast.txt'))
    p.add_argument('--force', action='store_true', help='score again even if the result file has the run')
    a = p.parse_args(argv)
    names = a.datasets or [n for n in dataset_table.table() if os.path.exists(dataset_table.path(n))]
    done = set()
    if os.path.exists(a.result_file) and not a.force:
        with open(a.result_file, encoding='utf-8', errors='ignore') as f:
            done = {line.strip() for line in f if line.startswith('long_term_forecast_')}
    for name in names:
        s = dataset_table.spec(name)
        if not os.path.exists(dataset_table.path(name)):
            print(f'{name}: {dataset_table.path(name)} not found, skipped (python scripts/fetch_replay.py downloads it)')
            continue
        sl = a.seq_len or s['seq_len']
        for pl in a.pred_lens or s['pred_lens']:
            todo = [m for m in a.methods if setting(name, sl, pl, m, s['data'], a.features)[1] not in done]
            if not todo:
                continue
            series, n = test_data(name, sl, pl, a.features)
            if n < 1:
                print(f'{name} pl={pl}: no test window, skipped')
                continue
            for m in todo:
                mse, mae = score(series, n, sl, pl, m, s['period'], a.features)
                mid, st = setting(name, sl, pl, m, s['data'], a.features)
                note = ' (period > seq_len: Naive)' if m == 'SNaive' and (s['period'] or 0) > sl else ''
                print(f'{mid}: mse {mse:.4f} mae {mae:.4f}{note}', flush=True)
                with open(a.result_file, 'a', encoding='utf-8') as f:
                    f.write(f'{st}  \nmse:{mse}, mae:{mae}, dtw:Not calculated\n\n')


if __name__ == '__main__':
    main()
