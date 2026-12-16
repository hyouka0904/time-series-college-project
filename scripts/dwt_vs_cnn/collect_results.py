#!/usr/bin/env python3
"""
Turn result_long_term_forecast.txt (written by run_matrix.py runs) into tables.

  python scripts/dwt_vs_cnn/collect_results.py [--result_file result_long_term_forecast.txt] [--out results_dwt_vs_cnn]

Writes <out>/runs.csv (one row per run), <out>/summary.csv (mean/std over seeds) and
<out>/summary.md (MSE mean±std per dataset x backbone x variant, change vs base, win counts).
"""
import argparse
import os
import re

import pandas as pd

ID_RE = re.compile(r'^long_term_forecast_(?P<dataset>[A-Za-z0-9]+)_(?P<seq_len>\d+)_(?P<pred_len>\d+)_'
                   r'(?P<backbone>[A-Za-z]+)_(?P<variant>dwt_nonorm|cnn_rand|base|norm|dwt|cnn)_s(?P<seed>\d+)_')
METRIC_RE = re.compile(r'mse:(?P<mse>[-\d.eE]+), mae:(?P<mae>[-\d.eE]+)')


def parse(path):
    rows, current = [], None
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            m = ID_RE.match(line)
            if m:
                current = m.groupdict()
                continue
            m = METRIC_RE.search(line)
            if m and current:
                rows.append({**current, 'mse': float(m['mse']), 'mae': float(m['mae'])})
                current = None
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ('seq_len', 'pred_len', 'seed'):
        df[c] = df[c].astype(int)
    # a re-run of the same id replaces the earlier result
    return df.drop_duplicates(['dataset', 'pred_len', 'backbone', 'variant', 'seed'], keep='last')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--result_file', default='result_long_term_forecast.txt')
    p.add_argument('--out', default='results_dwt_vs_cnn')
    a = p.parse_args()
    df = parse(a.result_file)
    if df.empty:
        raise SystemExit('no matrix runs found in ' + a.result_file)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, 'runs.csv'), index=False)

    keys = ['dataset', 'backbone', 'variant', 'pred_len']
    s = df.groupby(keys).agg(mse=('mse', 'mean'), mse_std=('mse', 'std'), mae=('mae', 'mean'),
                             mae_std=('mae', 'std'), seeds=('seed', 'nunique')).reset_index()
    s.to_csv(os.path.join(a.out, 'summary.csv'), index=False)

    avg = s.groupby(['dataset', 'backbone', 'variant'])[['mse', 'mae']].mean().reset_index()
    lines = ['# DWT vs CNN results', '', 'MSE averaged over the four horizons; seeds per cell in summary.csv.', '']
    for ds, g in avg.groupby('dataset'):
        t = g.pivot(index='backbone', columns='variant', values='mse')
        if 'base' in t:
            for v in [c for c in t.columns if c != 'base']:
                t[f'{v} vs base'] = (t[v] / t['base'] - 1).map(lambda x: f'{x:+.1%}')
        lines += [f'## {ds}', '', t.to_markdown(floatfmt='.3f'), '']

    # paired wins per (dataset, backbone, pred_len, seed) against base and against norm
    piv = df.pivot_table(index=['dataset', 'backbone', 'pred_len', 'seed'], columns='variant', values='mse')
    lines += ['## Wins (lower MSE, paired runs)', '']
    for ref in ('base', 'norm'):
        for v in [c for c in piv.columns if c not in ('base', ref)]:
            if ref in piv:
                pair = piv[[ref, v]].dropna()
                if len(pair):
                    lines.append(f'- {v} vs {ref}: {(pair[v] < pair[ref]).sum()}/{len(pair)}')
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
