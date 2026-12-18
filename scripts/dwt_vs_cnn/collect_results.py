#!/usr/bin/env python3
"""
Turn result_long_term_forecast.txt (written by run_matrix.py runs) into tables.

  python scripts/dwt_vs_cnn/collect_results.py [--result_file result_long_term_forecast.txt] [--out results_dwt_vs_cnn]

Writes <out>/runs.csv (one row per run, with cost columns when cost_long_term_forecast.txt exists),
<out>/summary.csv (mean/std over seeds) and <out>/summary.md (MSE per dataset x backbone x variant,
change vs base, paired win counts with a Wilcoxon signed-rank p-value, and a cost table).
Training-free baselines from scripts/baselines.py (model_id `<ds>_<seq>_<pred>_<Naive|SNaive|Mean>_base_s0`)
appear as their own backbones; when SNaive is there, every run also gets rel_mse / rel_mae (its score divided by
SNaive's on the same dataset and horizon, < 1 beats it) and summary.md a geometric-mean table of rel_mse.
If <out>/spectral.csv exists (spectral_stats.py), the summary also correlates the DWT gain over
`norm` with each dataset's high-frequency energy share.
"""
import argparse
import os
import re

import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ID_RE = re.compile(r'^long_term_forecast_(?P<dataset>[A-Za-z0-9]+)_(?P<seq_len>\d+)_(?P<pred_len>\d+)_'
                   r'(?P<backbone>[A-Za-z]+)_(?P<variant>dwt_nonorm|cnn_rand|plain|base|norm|graph|dwt|cnn)_s(?P<seed>\d+)'
                   r'(?:_cfg-(?P<tag>[A-Za-z0-9.-]+))?_')
METRIC_RE = re.compile(r'mse:(?P<mse>[-\d.eE]+), mae:(?P<mae>[-\d.eE]+)')
PROB_RE = re.compile(r'crps:(?P<crps>[-\d.eE]+), cov(?P<nominal>\d+):(?P<cov>[-\d.eE]+), width\d+:(?P<width>[-\d.eE]+)')
COST_RE = re.compile(r'params:(?P<params>\d+) epoch_s:(?P<epoch_s>[\d.]+) epochs:(?P<epochs>\d+) '
                     r'peak_mem_mb:(?P<peak_mem_mb>[\d.]+)')

KEY = ['dataset', 'seq_len', 'pred_len', 'backbone', 'variant', 'seed']  # seq_len too: the GUI can change it
BASELINES = ('Naive', 'SNaive', 'Mean')
REFERENCE = 'SNaive'


def add_relative(df, ref=REFERENCE):
    """rel_mse / rel_mae against baseline `ref` on the same dataset, seq_len and pred_len (NaN where it is missing)."""
    on = ['dataset', 'seq_len', 'pred_len']
    base = df[(df['backbone'] == ref) & (df['variant'] == 'base')].groupby(on)[['mse', 'mae']].mean()
    if base.empty:
        return df
    base = base.rename(columns={'mse': 'ref_mse', 'mae': 'ref_mae'}).reset_index()
    out = df.merge(base, on=on, how='left')
    out['rel_mse'] = out['mse'] / out['ref_mse']
    out['rel_mae'] = out['mae'] / out['ref_mae']
    return out.drop(columns=['ref_mse', 'ref_mae'])


def geomean(x):
    import numpy as np
    x = x.dropna()
    return float(np.exp(np.log(x).mean())) if len(x) else float('nan')


def ident(m):
    """Fields of an ID_RE match. Runs with non-default settings (the GUI tags them `_cfg-<tag>`
    after the seed) are kept apart as variant `<variant>+<tag>`."""
    d = m.groupdict()
    tag = d.pop('tag')
    if tag:
        d['variant'] = f"{d['variant']}+{tag}"
    return d


def parse_cost(path):
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            m, c = ID_RE.match(line.strip()), COST_RE.search(line)
            if m and c:
                rows.append({**ident(m), **{k: float(v) for k, v in c.groupdict().items()}})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ('seq_len', 'pred_len', 'seed'):
        df[col] = df[col].astype(int)
    return df.drop_duplicates(KEY, keep='last')


def parse(path):
    rows, current = [], None
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            m = ID_RE.match(line)
            if m:
                current = ident(m)
                continue
            m = METRIC_RE.search(line)
            if m and current:
                row = {**current, 'mse': float(m['mse']), 'mae': float(m['mae'])}
                p = PROB_RE.search(line)  # probabilistic runs (models/Prob.py, tag p<q|g|t>)
                if p:
                    row.update(crps=float(p['crps']), cov=float(p['cov']), cov_nominal=int(p['nominal']) / 100,
                               width=float(p['width']))
                rows.append(row)
                current = None
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ('seq_len', 'pred_len', 'seed'):
        df[c] = df[c].astype(int)
    # a re-run of the same id replaces the earlier result
    return df.drop_duplicates(KEY, keep='last')


def trait_lines(path, avg):
    """Spearman correlation of each dataset characteristic (scripts/data_traits.py) with the dataset's mean gain
    of dwt over norm and of norm over base. Few datasets: read it as a hint, not a test."""
    if not os.path.exists(path):
        return []
    tr = pd.read_csv(path).set_index('dataset')
    g = avg.pivot_table(index=['dataset', 'backbone'], columns='variant', values='mse')
    gains = {}
    if {'dwt', 'norm'} <= set(g.columns):
        gains['dwt over norm'] = (1 - g['dwt'] / g['norm']).groupby('dataset').mean()
    if {'norm', 'base'} <= set(g.columns):
        gains['norm over base'] = (1 - g['norm'] / g['base']).groupby('dataset').mean()
    rows = []
    for name, gain in gains.items():
        for col in ('trend', 'season', 'stationary', 'shift', 'scale', 'hf_share', 'forecast', 'corr'):
            t = pd.concat([tr[col], gain.rename('gain')], axis=1).dropna()
            if len(t) >= 4 and t[col].nunique() > 1:
                rho, pv = spearmanr(t[col], t['gain'])
                rows.append({'gain': name, 'trait': col, 'rho': rho, 'p': pv, 'n': len(t)})
    if not rows:
        return []
    return ['## Gain vs dataset characteristics (Spearman over datasets)', '',
            pd.DataFrame(rows).to_markdown(index=False, floatfmt='.3f'), '']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--result_file', default='result_long_term_forecast.txt')
    p.add_argument('--cost_file', default='cost_long_term_forecast.txt')
    p.add_argument('--out', default='results_dwt_vs_cnn')
    a = p.parse_args()
    df = parse(a.result_file)
    if df.empty:
        raise SystemExit('no matrix runs found in ' + a.result_file)
    os.makedirs(a.out, exist_ok=True)
    cost = parse_cost(a.cost_file)
    if not cost.empty:
        df = df.merge(cost, on=KEY, how='left')
    df = add_relative(df)
    df.to_csv(os.path.join(a.out, 'runs.csv'), index=False)

    keys = ['dataset', 'backbone', 'variant', 'pred_len']
    s = df.groupby(keys).agg(mse=('mse', 'mean'), mse_std=('mse', 'std'), mae=('mae', 'mean'),
                             mae_std=('mae', 'std'), seeds=('seed', 'nunique')).reset_index()
    s.to_csv(os.path.join(a.out, 'summary.csv'), index=False)

    avg = s.groupby(['dataset', 'backbone', 'variant'])[['mse', 'mae']].mean().reset_index()
    lines = ['# DWT vs CNN results', '', 'MSE averaged over the four horizons; seeds per cell in summary.csv.', '']
    base_mse = avg[avg['backbone'] == REFERENCE].set_index('dataset')['mse']
    for ds, g in avg[~avg['backbone'].isin(BASELINES)].groupby('dataset'):  # baselines: one note, not rows of NaN
        t = g.pivot(index='backbone', columns='variant', values='mse')
        if 'base' in t:
            for v in [c for c in t.columns if c != 'base']:
                t[f'{v} vs base'] = (t[v] / t['base'] - 1).map(lambda x: f'{x:+.1%}')
        lines += [f'## {ds}', '', t.to_markdown(floatfmt='.3f'), '']
        if ds in base_mse:
            lines += [f'{REFERENCE} (no training): {base_mse[ds]:.3f}', '']

    # paired wins per (dataset, backbone, pred_len, seed) against base and against norm
    piv = df.pivot_table(index=['dataset', 'backbone', 'seq_len', 'pred_len', 'seed'], columns='variant', values='mse')
    lines += ['## Wins (lower MSE, paired runs; Wilcoxon signed-rank, two-sided)', '']
    for ref in ('base', 'norm'):
        for v in [c for c in piv.columns if c not in ('base', ref)]:
            if ref in piv:
                pair = piv[[ref, v]].dropna()
                if len(pair):
                    d = pair[v] - pair[ref]
                    pv = wilcoxon(d).pvalue if len(pair) >= 6 and (d != 0).any() else float('nan')
                    lines.append(f'- {v} vs {ref}: {(d < 0).sum()}/{len(pair)} wins, '
                                 f'median change {(pair[v] / pair[ref] - 1).median():+.1%}, p={pv:.3g}')

    if 'rel_mse' in df:
        rel = df.groupby(['dataset', 'backbone', 'variant'])['rel_mse'].agg(geomean).reset_index()
        t = rel.pivot_table(index=['backbone', 'variant'], columns='dataset', values='rel_mse')
        t['all'] = rel.groupby(['backbone', 'variant'])['rel_mse'].agg(geomean)
        lines += ['', f'## MSE relative to {REFERENCE} (geometric mean over horizons and seeds; < 1 beats it)', '',
                  'Datasets whose period is longer than seq_len (Weather 144 > 96, ILI 52 > 36) fall back to Naive.', '',
                  t.sort_values('all').to_markdown(floatfmt='.3f'), '']

    if 'crps' in df and df['crps'].notna().any():
        pr = df.dropna(subset=['crps']).groupby(['dataset', 'backbone', 'variant'])[['crps', 'mae', 'cov', 'width']].mean()
        lines += ['', '## Probabilistic runs (mean over horizons and seeds)', '',
                  'CRPS from the quantile grid (equals MAE for a point forecast, so CRPS < MAE means the spread helps); '
                  'cov = share of true values inside the central interval (nominal in cov_nominal, usually 0.8).', '',
                  pr.to_markdown(floatfmt='.3f'), '']

    if 'params' in df:
        c = df.groupby(['backbone', 'variant'])[['params', 'epoch_s', 'peak_mem_mb']].median()
        lines += ['', '## Cost (median over runs)', '', c.to_markdown(floatfmt='.1f'), '']

    spec_path = os.path.join(a.out, 'spectral.csv')
    if os.path.exists(spec_path) and {'dwt', 'norm'} <= set(avg['variant']):
        spec = pd.read_csv(spec_path).groupby('dataset')['detail_energy_share'].mean()
        g = avg.pivot_table(index=['dataset', 'backbone'], columns='variant', values='mse')
        gain = (1 - g['dwt'] / g['norm']).groupby('dataset').mean().rename('dwt_gain_over_norm')
        t = pd.concat([spec, gain], axis=1).dropna()
        if len(t) >= 3:
            rho, pv = spearmanr(t['detail_energy_share'], t['dwt_gain_over_norm'])
            lines += ['## Gain vs high-frequency share', '', t.to_markdown(floatfmt='.3f'), '',
                      f'Spearman rho={rho:.2f}, p={pv:.3g} (n={len(t)} datasets)', '']
    lines += trait_lines(os.path.join(a.out, 'traits.csv'), avg)
    with open(os.path.join(a.out, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
