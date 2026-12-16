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


if __name__ == '__main__':
    test_parse_results_and_cost()
    print('ok test_parse_results_and_cost')
