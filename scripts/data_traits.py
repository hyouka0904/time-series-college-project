#!/usr/bin/env python3
"""Dataset characteristics, in the spirit of TFB's characteristic extractor (Qiu et al., VLDB 2024).

  python scripts/data_traits.py [--datasets ETTh1 Weather] [--out results_dwt_vs_cnn/traits.csv]

Computed per channel on the training split (TSLib's borders: ETT's 12/4/4 months, 70/10/20 for the rest),
then summarised per dataset (median over channels; at most --max_channels channels, chosen evenly):

  trend      trend strength      max(0, 1 - Var(R) / Var(T + R))    } classical decomposition with the dataset's
  season     seasonal strength   max(0, 1 - Var(R) / Var(S + R))    } period (Wang, Smith & Hyndman 2006)
  adf_p      ADF test p-value (constant, lags 12*(n/100)^(1/4), MacKinnon 1994/2010 approximation); small = stationary
  stationary share of channels with adf_p < 0.05
  shift      |mean(test) - mean(train)| / std(train): how far the level moves out of the training range
  scale      std(test) / std(train)
  hf_share   share of spectral energy above half the Nyquist frequency (what a one-level DWT puts in cD)
  forecast   forecastability 1 - spectral entropy / log(#freqs) (Goerg 2013): 1 = one sinusoid, 0 = white noise
  corr       mean |Pearson correlation| between channels (training split)

Only numpy and pandas: no statsmodels needed. The GUI's 資料特性 tab calls traits() through gui/runs.py.
"""
import argparse
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import dataset_table  # noqa: E402

FIELDS = ['trend', 'season', 'adf_p', 'stationary', 'shift', 'scale', 'hf_share', 'forecast', 'corr']
MAX_LEN = 20000  # last points of the training split used for decomposition, ADF and spectra

# MacKinnon (2010) response-surface coefficients for the ADF test with a constant, one series
# (as in statsmodels.tsa.adfvalues: tau_star_c, tau_min_c, tau_max_c, tau_c_smallp, tau_c_largep).
_TAU_STAR, _TAU_MIN, _TAU_MAX = -1.61, -18.83, 2.74
_SMALLP = [2.1659, 1.4412, 0.038269]
_LARGEP = [1.7339, 9.3202 * 1e-1, -1.2745 * 1e-1, -1.0368 * 1e-2]


def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def adf_pvalue(t):
    if t > _TAU_MAX:
        return 1.0
    if t < _TAU_MIN:
        return 0.0
    c = _SMALLP if t <= _TAU_STAR else _LARGEP
    return _ncdf(sum(k * t ** i for i, k in enumerate(c)))


def adf(x, maxlag=None):
    """Augmented Dickey-Fuller t-statistic and p-value, regression with a constant, fixed lag order."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    k = int(12 * (n / 100) ** 0.25) if maxlag is None else maxlag
    k = max(0, min(k, n // 4))
    dx = np.diff(x)
    y = dx[k:]
    cols = [x[k:-1], np.ones(len(y))] + [dx[k - i:-i] for i in range(1, k + 1)]
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    t = beta[0] / math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else 0.0
    return float(t), adf_pvalue(t)


def _moving_average(x, w):
    """Centred moving average (2xw for even w, as in classical decomposition); NaN at the ends."""
    if w % 2 == 0:
        k = np.r_[0.5, np.ones(w - 1), 0.5] / w
    else:
        k = np.ones(w) / w
    out = np.full(len(x), np.nan)
    v = np.convolve(x, k, mode='valid')
    s = (len(k) - 1) // 2
    out[s:s + len(v)] = v
    return out


def strengths(x, period):
    """(trend strength, seasonal strength) from a classical additive decomposition."""
    x = np.asarray(x, dtype=np.float64)
    if period and 2 <= period <= len(x) // 3:
        trend = _moving_average(x, period)
        det = x - trend
        phase = np.arange(len(x)) % period
        means = np.array([np.nanmean(det[phase == p]) for p in range(period)])
        seasonal = (means - means.mean())[phase]
    else:  # no usable period: trend from a long moving average, no seasonal part
        trend = _moving_average(x, max(3, len(x) // 20) | 1)
        seasonal = np.zeros(len(x))
    ok = ~np.isnan(trend)
    r = (x - trend - seasonal)[ok]
    vr = np.var(r)
    ft = max(0.0, 1 - vr / np.var(trend[ok] + r)) if np.var(trend[ok] + r) > 0 else 0.0
    fs = max(0.0, 1 - vr / np.var(seasonal[ok] + r)) if period and np.var(seasonal[ok] + r) > 0 else 0.0
    return float(ft), float(fs)


def spectrum_stats(x):
    """(high-frequency energy share, forecastability) from the periodogram of the demeaned series."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[1:]  # drop the mean
    if p.sum() <= 0:
        return 0.0, 0.0
    hf = p[len(p) // 2:].sum() / p.sum()
    q = p / p.sum()
    ent = -(q[q > 0] * np.log(q[q > 0])).sum() / math.log(len(q))
    return float(hf), float(1 - ent)


def splits(name, rows):
    """(train_end, test_start, test_end) row indices as TSLib's Dataset classes use them."""
    data = dataset_table.spec(name)['data']
    if data in ('ETTh1', 'ETTh2'):
        m = 30 * 24
        return 12 * m, 16 * m, 20 * m
    if data in ('ETTm1', 'ETTm2'):
        m = 30 * 24 * 4
        return 12 * m, 16 * m, 20 * m
    return int(rows * 0.7), rows - int(rows * 0.2), rows


def load(name):
    """Column names and values [rows, channels] of a dataset CSV (date column dropped, target last)."""
    import pandas as pd
    s = dataset_table.spec(name)
    df = pd.read_csv(dataset_table.path(name))
    cols = [c for c in df.columns if c != 'date']
    if s['target'] in cols:  # TSLib's custom loader moves the target to the end
        cols = [c for c in cols if c != s['target']] + [s['target']]
    return cols, df[cols].to_numpy(dtype=np.float64)


def traits(name, max_channels=32):
    """Characteristics of dataset `name` (see the module docstring), as a dict."""
    s = dataset_table.spec(name)
    cols, v = load(name)
    tr_end, te_start, te_end = splits(name, len(v))
    train, test = v[:tr_end], v[te_start:te_end]
    pick = np.unique(np.linspace(0, v.shape[1] - 1, min(max_channels, v.shape[1])).round().astype(int))
    rows = []
    for c in pick:
        x = train[-MAX_LEN:, c]
        sd = x.std()
        if sd == 0:
            continue
        ft, fs = strengths(x, s['period'])
        _, p = adf(x[-5000:])  # ADF on the last 5000 points keeps the regression cheap
        hf, fc = spectrum_stats(x)
        tsd = train[:, c].std()
        rows.append(dict(trend=ft, season=fs, adf_p=p, stationary=float(p < 0.05),
                         shift=abs(test[:, c].mean() - train[:, c].mean()) / tsd, scale=test[:, c].std() / tsd,
                         hf_share=hf, forecast=fc))
    if rows:
        out = {k: float(np.median([r[k] for r in rows])) for k in FIELDS if k not in ('stationary', 'corr')}
        out['stationary'] = float(np.mean([r['stationary'] for r in rows]))
    else:  # every channel constant
        out = {k: None for k in FIELDS if k != 'corr'}
    live = [c for c in pick if train[-MAX_LEN:, c].std() > 0]  # a constant channel has no correlation
    if len(live) > 1:
        cm = np.corrcoef(train[-MAX_LEN:, live].T)
        out['corr'] = float(np.mean(np.abs(cm[np.triu_indices(len(live), 1)])))
    else:
        out['corr'] = None
    out.update(dataset=name, channels=int(v.shape[1]), used_channels=len(rows), period=s['period'],
               train_rows=int(tr_end), rows=int(len(v)))
    # constant channels are skipped, and an all-constant set has no traits: None, not NaN (NaN is not JSON)
    return {k: (None if isinstance(x, float) and not math.isfinite(x) else x) for k, x in out.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', nargs='+', help='default: every dataset whose file exists')
    p.add_argument('--max_channels', type=int, default=32)
    p.add_argument('--out', default=os.path.join(ROOT, 'results_dwt_vs_cnn', 'traits.csv'))
    a = p.parse_args(argv)
    import pandas as pd
    names = a.datasets or [n for n in dataset_table.table() if os.path.exists(dataset_table.path(n))]
    df = pd.DataFrame([traits(n, a.max_channels) for n in names])
    df = df[['dataset', 'channels', 'period'] + FIELDS + ['used_channels', 'train_rows', 'rows']]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.drop(columns=['used_channels', 'train_rows', 'rows']).to_markdown(index=False, floatfmt='.3f'))
    print(f'\n-> {a.out}')


if __name__ == '__main__':
    main()
