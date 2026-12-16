#!/usr/bin/env python3
"""
Frequency profile of each dataset, to explain where the DWT helps.

For every channel of the training split (z-scored, as the models see it) this computes
  detail_energy_share  energy in the level-1 detail band cD / total energy (db2 by default)
  spectral_flatness    geometric / arithmetic mean of the power spectrum (1 = white noise)
  lag1_autocorr        autocorrelation at lag 1
and writes results_dwt_vs_cnn/spectral.csv, which collect_results.py correlates with the gains.

  python scripts/dwt_vs_cnn/spectral_stats.py [--datasets ETTh1 ...] [--wavelet db2]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pywt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_matrix import DATASETS  # noqa: E402

# Train-split end, as in data_provider/data_loader.py
ETT_HOUR_END, ETT_MIN_END = 12 * 30 * 24, 12 * 30 * 24 * 4


def train_part(name, df):
    values = df.drop(columns=['date']).to_numpy(dtype=float)
    if name in ('ETTh1', 'ETTh2'):
        return values[:ETT_HOUR_END]
    if name in ('ETTm1', 'ETTm2'):
        return values[:ETT_MIN_END]
    return values[:int(len(values) * 0.7)]


def profile(x, wavelet):
    x = (x - x.mean()) / (x.std() + 1e-8)
    cA, cD = pywt.dwt(x, wavelet, mode='symmetric')
    p = np.abs(np.fft.rfft(x))[1:] ** 2 + 1e-12
    return {'detail_energy_share': float((cD ** 2).sum() / ((cA ** 2).sum() + (cD ** 2).sum())),
            'spectral_flatness': float(np.exp(np.log(p).mean()) / p.mean()),
            'lag1_autocorr': float(np.corrcoef(x[:-1], x[1:])[0, 1])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Exchange', 'Weather', 'ILI'])
    p.add_argument('--wavelet', default='db2')
    p.add_argument('--out', default='results_dwt_vs_cnn')
    a = p.parse_args()
    rows = []
    for ds in a.datasets:
        root, file = DATASETS[ds][:2]
        path = os.path.join(root, file)
        if not os.path.exists(path):
            print(f'skip {ds}: {path} not found')
            continue
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c != 'date']
        data = train_part(ds, df)
        for j, c in enumerate(cols):
            rows.append({'dataset': ds, 'channel': c, **profile(data[:, j], a.wavelet)})
    out = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    out.to_csv(os.path.join(a.out, 'spectral.csv'), index=False)
    print(out.groupby('dataset')[['detail_energy_share', 'spectral_flatness', 'lag1_autocorr']].mean().round(3))


if __name__ == '__main__':
    main()
