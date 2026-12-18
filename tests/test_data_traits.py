"""scripts/data_traits.py on synthetic series (no datasets needed).  python -m pytest tests/test_data_traits.py"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import data_traits as d  # noqa: E402


def test_adf_pvalue_matches_critical_values():
    # MacKinnon critical values for the constant-only case, large n: 1% -3.43, 5% -2.86, 10% -2.57
    for t, p in ((-3.43, 0.01), (-2.86, 0.05), (-2.57, 0.10)):
        assert abs(d.adf_pvalue(t) - p) < 0.003
    assert d.adf_pvalue(-30) == 0.0 and d.adf_pvalue(5) == 1.0


def test_adf_separates_noise_from_random_walk():
    r = np.random.default_rng(0)
    assert d.adf(r.normal(size=3000))[1] < 0.01
    assert d.adf(np.cumsum(r.normal(size=3000)))[1] > 0.1


def test_strengths_and_spectrum():
    r = np.random.default_rng(1)
    t = np.arange(4000)
    x = 3 * np.sin(2 * np.pi * t / 24) + 0.01 * t + r.normal(size=4000)
    ft, fs = d.strengths(x, 24)
    assert ft > 0.9 and fs > 0.7
    ft, fs = d.strengths(r.normal(size=4000), 24)
    assert ft < 0.2 and fs < 0.05
    hf, fc = d.spectrum_stats(np.sin(2 * np.pi * t / 24))
    assert hf < 0.01 and fc > 0.8
    hf, fc = d.spectrum_stats(r.normal(size=4000))
    assert 0.4 < hf < 0.6 and fc < 0.1


def test_traits_of_an_uploaded_csv(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    from test_gui import hourly_csv
    saved, d.dataset_table.USER_DIR = d.dataset_table.USER_DIR, str(tmp_path)
    try:
        d.dataset_table.add('Syn', hourly_csv(3000))
        t = d.traits('Syn')
        assert t['period'] == 24 and t['channels'] == 3 and t['season'] > 0.9 and t['stationary'] == 1.0
        assert t['shift'] < 0.1 and abs(t['scale'] - 1) < 0.1
    finally:
        d.dataset_table.USER_DIR = saved


def test_constant_dataset_gives_json_safe_traits(tmp_path):
    import json
    saved, d.dataset_table.USER_DIR = d.dataset_table.USER_DIR, str(tmp_path)
    try:
        rows = ['date,a,b'] + [f'2020-01-01 00:00:00,1,2'.replace('00:00', f'{i // 60:02d}:{i % 60:02d}', 1) for i in range(1200)]
        d.dataset_table.add('Flat', '\n'.join(rows))
        t = d.traits('Flat')
        json.loads(json.dumps(t, allow_nan=False))
        assert t['trend'] is None and t['used_channels'] == 0
    finally:
        d.dataset_table.USER_DIR = saved
