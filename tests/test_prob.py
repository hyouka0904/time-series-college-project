"""models/Prob.py: distribution heads on point models, training-loop hook, metrics and naming.

    python -m pytest tests/test_prob.py      (CPU, a few seconds)
"""
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from run import build_parser  # noqa: E402
from models.Prob import DEFAULT_LEVELS, Model  # noqa: E402


def make(head, inner='DLinear', extra='', pred=24):
    a = build_parser().parse_args(
        f'--task_name long_term_forecast --is_training 1 --model_id x --model Prob --prob_model {inner} '
        f'--prob_head {head} --data ETTh1 --seq_len 96 --label_len 48 --pred_len {pred} --enc_in 7 --dec_in 7 '
        f'--c_out 7 --d_model 16 --d_ff 16 {extra}'.split())
    a.device = torch.device('cpu')
    return Model(a)


def batch(scale=5.0):
    torch.manual_seed(0)
    return (torch.randn(4, 96, 7) * scale + 3, torch.randn(4, 96, 4), torch.zeros(4, 72, 7), torch.randn(4, 72, 4))


@pytest.mark.parametrize('head', ['quantile', 'gaussian', 'student_t'])
@pytest.mark.parametrize('inner', ['DLinear', 'DWT', 'iTransformer'])
def test_forward_backward_and_monotone_quantiles(head, inner):
    m = make(head, inner, '--backbone_model DLinear' if inner == 'DWT' else '')
    out = m(*batch())
    assert out.shape == (4, 24, 7)
    m.prob_loss(torch.randn(4, 24, 7)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.inner.parameters())  # trains the backbone
    q = m.quantiles([0.1, 0.5, 0.9])
    assert q.shape == (4, 24, 7, 3) and (q[..., 1:] >= q[..., :-1] - 1e-5).all()
    if head != 'student_t':  # the median / mean is the point forecast
        assert torch.allclose(q[..., 1], out, atol=1e-4)


def test_quantile_levels_and_ms_slice():
    m = make('quantile', extra='--quantiles 0.2 0.8')
    assert m.levels == [0.2, 0.5, 0.8]  # 0.5 is always added
    m(*batch())
    y = torch.randn(4, 24, 1)
    assert m.prob_loss(y, f_dim=-1).ndim == 0  # MS: only the target channel is scored
    assert m.quantiles(f_dim=-1).shape == (4, 24, 1, 3)
    assert make('gaussian').levels == DEFAULT_LEVELS


def test_pinball_loss_is_mae_for_the_median():
    m = make('quantile', extra='--quantiles 0.5')
    out = m(*batch())
    y = torch.randn(4, 24, 7)
    assert torch.allclose(m.prob_loss(y), 0.5 * (y - out).abs().mean(), atol=1e-6)


def test_flat_window_keeps_gaussian_loss_finite():
    m = make('gaussian')
    x, xm, d, dm = batch()
    x = torch.ones_like(x)  # sd ~ 0: the absolute sigma floor must keep the NLL bounded
    m(x, xm, d, dm)
    assert torch.isfinite(m.prob_loss(torch.full((4, 24, 7), 50.0)))


def test_names_and_commands():
    sys.path.insert(0, os.path.join(ROOT, 'gui'))
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'dwt_vs_cnn'))
    import runs
    import run_matrix
    from test_gui import cfg
    n = runs.normalize(cfg(tr__prob='student_t', tr__seeds='1', ds__pred=[96]))
    r = runs.build_runs(n)[0]
    assert r['mid'] == 'ETTh1_96_96_DLinear_dwt_s1_cfg-pt'
    i = r['argv'].index('--model')
    assert r['argv'][i:i + 5] == ['--model', 'Prob', '--prob_model', 'DWT', '--prob_head']
    assert '--backbone_model' in r['argv']
    with pytest.raises(runs.ConfigError):
        runs.normalize(cfg(tr__prob='banana'))
    assert runs.normalize(cfg(tr__prob='點預測'))['prob'] is None

    class A:
        batch_size, train_epochs, patience, learning_rate, num_workers, no_gpu, prob_head = 32, 10, 3, 1e-4, 4, False, 'quantile'
    mid, cmd = run_matrix.build_cmd('ETTh1', 96, 'DLinear', 'base', 1, A)
    assert mid == 'ETTh1_96_96_DLinear_base_s1_cfg-pq' and cmd[cmd.index('--model') + 1] == 'Prob'


def test_collect_parses_probabilistic_lines(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'dwt_vs_cnn'))
    import collect_results as cr
    f = tmp_path / 'r.txt'
    f.write_text('long_term_forecast_ETTh1_96_96_DLinear_base_s1_cfg-pq_Prob_ETTh1_x  \n'
                 'mse:0.39, mae:0.40, dtw:Not calculated, crps:0.31, cov80:0.76, width80:1.24\n\n'
                 'long_term_forecast_ETTh1_96_96_DLinear_base_s1_DLinear_ETTh1_x  \nmse:0.38, mae:0.40, dtw:Not calculated\n\n')
    df = cr.parse(str(f)).set_index('variant')
    assert df.loc['base+pq', 'crps'] == 0.31 and df.loc['base+pq', 'cov_nominal'] == 0.8
    assert df.loc['base', 'crps'] != df.loc['base', 'crps']  # NaN for point runs


def test_inner_aux_loss_is_passed_on_and_student_t_chunks():
    m = make('student_t')
    m.inner.aux_loss = torch.tensor(0.25)
    assert m.aux_loss is m.inner.aux_loss  # TimeBase / DUET keep their extra loss inside Prob
    m(*batch())
    q = m.quantiles([0.1, 0.5, 0.9], samples=100_000)  # forces several channel chunks
    assert q.shape == (4, 24, 7, 3) and (q[..., 1:] >= q[..., :-1]).all()


def test_data_parallel_is_refused():
    with pytest.raises(ValueError, match='use_multi_gpu'):
        make('quantile', extra='--use_multi_gpu')
