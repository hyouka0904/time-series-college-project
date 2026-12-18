"""Numerical checks for the forecasting equations, independent of datasets."""
from types import SimpleNamespace

import torch

from layers.FourierCorrelation import FourierBlock, FourierCrossAttention
from models import FreTS, TSMixer


def config(**options):
    return SimpleNamespace(task_name="long_term_forecast", seq_len=8, pred_len=3,
                           enc_in=3, e_layers=1, d_model=4, dropout=0., **options)


def test_frets_dense_complex_projection():
    model = FreTS.Model(config(channel_independence=0))
    x = torch.tensor([[[[1+2j, 0j]]]])
    w = torch.tensor([[0., 3.], [0., 0.]])
    zero = torch.zeros_like(w)
    y = model.FreMLP(1, 1, 1, x, w, zero, 0, 0)
    torch.testing.assert_close(y[..., 1], torch.full_like(y[..., 1], 2.99+5.99j))


def test_frets_integer_channel_flag():
    for flag in (0, 1):
        model = FreTS.Model(config(channel_independence=flag))
        model.forecast(torch.randn(2, 8, 3)).sum().backward()
        assert (model.r1.grad is None) == bool(flag)


def test_fourier_mode_is_not_shifted():
    block = FourierBlock(1, 1, 1, 8, modes=1)
    block.index = [2]
    with torch.no_grad():
        block.weights1.fill_(1)
        block.weights2.zero_()
    x = torch.tensor([1., 0., -1., 0.] * 2).view(1, 8, 1, 1)
    torch.testing.assert_close(block(x, x, x, None)[0], x)


def test_fourier_cross_uses_values():
    layer = FourierCrossAttention(2, 2, 8, 6, modes=2, num_heads=1,
                                  mode_select_method="low", activation="softmax")
    q, k = torch.randn(2, 8, 1, 2), torch.randn(2, 6, 1, 2)
    v = torch.zeros_like(k, requires_grad=True)
    out, _ = layer(q, k, v, None)
    torch.testing.assert_close(out, torch.zeros_like(q))
    out.mean().backward()
    assert v.grad.abs().sum() > 0


def test_tsmixer_batch_axes_and_singleton():
    model = TSMixer.Model(config())
    block = model.model[0]
    assert sum(isinstance(m, torch.nn.Linear) for m in block.temporal) == 1
    x = torch.randn(4, 8, 3)
    y = block.time_norm(x)
    torch.testing.assert_close(y.mean(0), torch.zeros_like(x[0]), atol=1e-5, rtol=0)
    for batch in (x, x[:1]):
        out = model(batch, None, None, None)
        assert out.shape == (len(batch), 3, 3) and out.isfinite().all()
        out.mean().backward()


def test_mamba_full_scan_matches_streaming():
    from layers.MambaBlock import Mamba_TimeVariant

    for dynamic in (True, False):
        block = Mamba_TimeVariant(4, d_state=3, d_conv=3 if dynamic else 0,
                                  timevariant_dt=dynamic, timevariant_B=dynamic,
                                  timevariant_C=dynamic, use_D=dynamic)
        x = torch.randn(2, 6, 4, requires_grad=True)
        y = block(x)
        with torch.no_grad():
            cache = block.allocate_inference_cache(2, 6)
            stream = torch.cat([block.step(token, *cache)[0] for token in x.split(1, 1)], 1)
        torch.testing.assert_close(y, stream)
        y.sum().backward()
        assert x.grad.isfinite().all()


def test_time_mixer_selects_each_series_frequency():
    from models.TimeMixer import DFT_series_decomp

    t = torch.arange(9) * (2 * torch.pi / 9)
    tones = torch.stack([t.sin(), (2 * t).cos()], dim=-1)
    signal = torch.stack([tones, 3 * tones.flip(-1)]) + 5
    season, trend = DFT_series_decomp(top_k=1)(signal)
    torch.testing.assert_close(season, signal - 5)
    torch.testing.assert_close(trend, torch.full_like(signal, 5))


def test_m4_validation_and_history(monkeypatch):
    import numpy as np
    from data_provider.data_loader import Dataset_M4
    from data_provider.m4 import M4Dataset

    items = np.array([np.arange(50.), np.arange(52.)], dtype=object)
    def load(training, dataset_file):
        assert training
        return SimpleNamespace(groups=np.array(['Weekly'] * 2), ids=np.array(['W1', 'W2']), values=items)
    monkeypatch.setattr(M4Dataset, 'load', load)
    def split(flag):
        return Dataset_M4(SimpleNamespace(), '.', flag=flag, size=(26, 13, 13),
                          seasonal_patterns='Weekly').timeseries
    for train, val, full in zip(split('train'), split('val'), split('history')):
        assert len(val) == 13
        np.testing.assert_array_equal(np.concatenate([train, val]), full)


def test_uea_holdout(monkeypatch):
    import pandas as pd
    import numpy as np
    from data_provider.data_loader import UEAloader

    def load(self, root_path, file_list=None, flag=None):
        assert flag == 'TRAIN'
        self.class_names = pd.Index(['a', 'b'])
        return pd.DataFrame({'v': np.arange(40.)}, index=np.repeat(np.arange(20), 2)), pd.DataFrame({'y': [0, 1] * 10})
    monkeypatch.setattr(UEAloader, 'load_all', load)
    args = SimpleNamespace(seed=2021)
    train, val = [UEAloader(args, '.', flag=f) for f in ('TRAIN', 'VAL')]
    assert not set(train.all_IDs).intersection(val.all_IDs)
    assert val.labels_df.y.value_counts().to_dict() == {0: 2, 1: 2}
    assert args.uea_stats[0].v == train.all_df.v.mean()


def test_real_model_registry(monkeypatch):
    """Exercise all non-foundation upstream models with the CLI configuration."""
    import importlib
    import numpy as np
    from pathlib import Path
    from run import build_parser

    from models import Koopa

    monkeypatch.setattr(Koopa.Model, '_get_mask_spectrum', lambda self, args: torch.tensor([1, 2]))
    exclude = set('CNN Graph DWT __init__ Moirai Chronos Chronos2 TimesFM TiRex TimeMoE Sundial'.split())
    # ported models need model-specific flags (--cycle, ...); tests/test_added_models.py covers them
    exclude |= set('CycleNet TQNet SparseTSF FITS TimeBase SOFTS xPatch TimeKAN TimeBridge DUET'.split())
    parser = build_parser()
    for path in sorted((Path(__file__).parents[1] / 'models').glob('*.py')):
        name = path.stem
        if name in exclude:
            continue
        torch.manual_seed(2021)
        np.random.seed(2021)
        args = parser.parse_args(['--task_name', 'long_term_forecast', '--is_training', '1',
                                  '--model_id', 'probe', '--model', name, '--data', 'ETTh1',
                                  '--d_model', '32', '--d_ff', '32', '--n_heads', '4', '--no_use_gpu'])
        args.device = torch.device('cpu')
        x, marks = torch.randn(2, 96, 7), torch.randn(2, 96, 4)
        expected = x.shape
        if name == 'MambaSingleLayer':
            args.task_name, args.num_class = 'classification', 3
            marks, expected = torch.ones(2, 96), (2, 3)
        if name == 'KANAD':
            args.task_name = 'anomaly_detection'
        if name == 'ETSformer':
            args.d_layers = args.e_layers
        if name == 'TimeMixer':
            args.down_sampling_layers, args.down_sampling_window, args.down_sampling_method = 3, 2, 'avg'
        model = importlib.import_module('models.' + name).Model(args)
        y = model(x, marks, torch.randn(2, 144, 7), torch.randn(2, 144, 4))
        assert y.shape == expected and y.isfinite().all(), name
        y.square().mean().backward()


def test_timefilter_non_divisible_patches_and_gate_gradient():
    from models.TimeFilter import Model
    args = config(patch_len=3, n_heads=2, d_ff=4, alpha=0.1, top_p=0.5, pos=1)
    model = Model(args)
    out, aux = model(torch.randn(2, 8, 3), None, None, None, return_aux=True)
    assert out.shape == (2, 3, 3)
    aux.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if 'gate' in name)


def test_mamba_horizon_guard():
    import pytest
    from models import Mamba, MambaSimple

    args = config()
    args.pred_len = args.seq_len + 1
    for module in (Mamba, MambaSimple):
        with pytest.raises(ValueError, match='pred_len <= seq_len'):
            module.Model(args)
