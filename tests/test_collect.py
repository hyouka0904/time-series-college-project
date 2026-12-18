"""Tests for scripts/dwt_vs_cnn/collect_results.py parsing.  python tests/test_collect.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'dwt_vs_cnn'))
import collect_results as cr  # noqa: E402

TAIL = '_DWT_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0'


def write(text):
    f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.txt')
    f.write(text)
    f.close()
    return f.name


def test_parse_results_and_cost():
    res = write(''.join(f'long_term_forecast_ETTh1_96_96_DLinear_{v}_s{s}{TAIL}  \nmse:{m}, mae:0.4, dtw:Not calculated\n\n'
                        for v, s, m in [('dwt_nonorm', 1, .5), ('cnn_rand', 1, .6), ('plain', 1, .7), ('dwt', 1, .8),
                                        ('dwt', 1, .9), ('dwt', '1_cfg-haar-dm256', .3),
                                        ('graph', '1_cfg-g1a2b3c4d', .2)]))
    df = cr.parse(res)
    assert set(df.variant) == {'dwt_nonorm', 'cnn_rand', 'plain', 'dwt', 'dwt+haar-dm256', 'graph+g1a2b3c4d'}
    assert df[df.variant == 'dwt'].mse.item() == .9  # a re-run replaces the earlier result
    cost = write(f'long_term_forecast_ETTh1_96_96_DLinear_dwt_s1{TAIL} params:3800 epoch_s:1.250 epochs:7 '
                 f'peak_mem_mb:12.5\n')
    c = cr.parse_cost(cost)
    assert c.params.item() == 3800 and c.epochs.item() == 7


def test_relative_to_seasonal_naive():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import baselines
    lines = [f'long_term_forecast_ETTh1_96_96_DLinear_dwt_s1{TAIL}  \nmse:0.4, mae:0.4\n\n',
             f'long_term_forecast_ETTh1_96_96_DLinear_dwt_s2{TAIL}  \nmse:0.1, mae:0.4\n\n',
             f'long_term_forecast_ETTh1_96_192_DLinear_dwt_s1{TAIL}  \nmse:0.9, mae:0.4\n\n']
    for m, v in (('SNaive', 0.8), ('Naive', 1.6)):
        lines.append(f'{baselines.setting("ETTh1", 96, 96, m, "ETTh1", "M")[1]}  \nmse:{v}, mae:0.8\n\n')
    lines.append(f'{baselines.setting("ETTh1", 192, 96, "SNaive", "ETTh1", "M")[1]}  \nmse:9.9, mae:0.8\n\n')  # other seq_len
    df = cr.add_relative(cr.parse(write(''.join(lines))))
    assert set(df.backbone) == {'DLinear', 'SNaive', 'Naive'}
    r = df.set_index(['backbone', 'seq_len', 'pred_len', 'seed'])['rel_mse']
    assert r[('DLinear', 96, 96, 1)] == 0.5 and r[('Naive', 96, 96, 0)] == 2.0  # not mixed with the seq_len 192 SNaive
    assert r[('DLinear', 96, 192, 1)] != r[('DLinear', 96, 192, 1)]  # no SNaive at 192: NaN
    assert len(df[df.backbone == 'SNaive']) == 2  # runs differing only in seq_len are both kept
    assert abs(cr.geomean(df[df.backbone == 'DLinear'].rel_mse) - 0.25) < 1e-9  # sqrt(0.5 * 0.125)


def test_baseline_predictions():
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import baselines
    x = np.arange(10, dtype=float).reshape(1, 10, 1)
    assert baselines.predict('Naive', x, 3, 4).ravel().tolist() == [9, 9, 9]
    assert baselines.predict('SNaive', x, 6, 4).ravel().tolist() == [6, 7, 8, 9, 6, 7]
    assert baselines.predict('SNaive', x, 2, 12).ravel().tolist() == [9, 9]  # period > seq_len: Naive
    assert baselines.predict('Mean', x, 2, 4).ravel().tolist() == [4.5, 4.5]
    series = np.arange(20, dtype=float)[:, None]
    mse, mae = baselines.score(series, 20 - 5 - 2 + 1, 5, 2, 'Naive', None, 'M')
    assert mse == (1 + 4) / 2 and mae == 1.5


def test_baselines_skip_missing_files(tmp_path, capsys):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import baselines
    saved = baselines.dataset_table.BUILTIN['ECL']
    baselines.dataset_table.BUILTIN['ECL'] = ('./nowhere/', 'none.csv') + saved[2:]
    try:
        baselines.main(['--datasets', 'ECL', '--result_file', str(tmp_path / 'r.txt')])
    finally:
        baselines.dataset_table.BUILTIN['ECL'] = saved
    assert 'not found, skipped' in capsys.readouterr().out and not (tmp_path / 'r.txt').exists()


def test_prune_removes_quantile_arrays(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    from artifacts import prune
    cmd = ['--task_name', 'long_term_forecast', '--model_id', 'm', '--model', 'Prob', '--data', 'ETTh1']
    d = tmp_path / 'results' / 'long_term_forecast_m_Prob_ETTh1_x'
    d.mkdir(parents=True)
    for n in ('pred.npy', 'true.npy', 'q_lo.npy', 'q_hi.npy', 'metrics.npy'):
        (d / n).write_bytes(b'0')
    prune(cmd, root=tmp_path)
    assert sorted(os.listdir(d)) == ['metrics.npy']

def test_baseline_chunks_do_not_change_scores():
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))
    import baselines
    series = np.random.default_rng(0).normal(size=(500, 3))
    n = 500 - 24 - 12 + 1
    a = baselines.score(series, n, 24, 12, 'SNaive', 6, 'M')
    b = baselines.score(series, n, 24, 12, 'SNaive', 6, 'M', max_elems=200)  # two windows per chunk
    assert np.allclose(a, b)

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
