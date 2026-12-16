"""
Smoke tests for the DWT / CNN wrappers. CPU only, synthetic data, ~1 minute.

    python -m pytest tests/test_multires.py -q      # or: python tests/test_multires.py
"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DWT, CNN  # noqa: E402
from models.CNN import LearnableFilterBank  # noqa: E402
from layers.DWT_Decomposition import Decomposition  # noqa: E402

BACKBONES = ['DLinear', 'TSMixer', 'Transformer', 'Autoformer', 'iTransformer']


def make_args(**kw):
    a = dict(task_name='long_term_forecast', seq_len=96, label_len=48, pred_len=96, enc_in=7, dec_in=7, c_out=7,
             d_model=32, n_heads=4, e_layers=1, d_layers=1, d_ff=32, factor=3, dropout=0.0, embed='timeF',
             freq='h', activation='gelu', moving_avg=25, distil=True, output_attention=False, batch_size=4,
             use_amp=False, device=torch.device('cpu'), backbone_model='DLinear', wavelet='db2', dwt_level=1,
             dwt_no_decomp=0, mr_norm=1, cnn_kernel=4, cnn_init='db2', cnn_freeze=0, individual=False,
             use_norm=1, top_k=5, num_kernels=6, down_sampling_layers=0, down_sampling_window=1,
             down_sampling_method=None, channel_independence=1, decomp_method='moving_avg', seg_len=48,
             expand=2, d_conv=4, num_class=1, patch_len=16)
    a.update(kw)
    return SimpleNamespace(**a)


def run(model_mod, args):
    m = model_mod.Model(args).eval()
    x = torch.randn(args.batch_size, args.seq_len, args.enc_in)
    with torch.no_grad():
        y = m(x, None, None, None)
    assert y.shape == (args.batch_size, args.pred_len, args.c_out), y.shape
    assert torch.isfinite(y).all()
    return m


def test_shapes_all_backbones():
    for mod in (DWT, CNN):
        for bb in BACKBONES:
            run(mod, make_args(backbone_model=bb))


def test_odd_lengths_and_short_horizon():
    # ILI-like settings: seq 36 / pred 24, and odd lengths
    for mod in (DWT, CNN):
        run(mod, make_args(seq_len=36, label_len=18, pred_len=24))
        run(mod, make_args(seq_len=95, label_len=48, pred_len=97, backbone_model='Transformer'))


def test_label_len_longer_than_subband():
    for mod in (DWT, CNN):
        run(mod, make_args(seq_len=36, label_len=36, pred_len=24, backbone_model='Transformer'))


def test_ms_features():
    # features=MS: 7 inputs, 1 target (last column)
    for mod in (DWT, CNN):
        run(mod, make_args(c_out=1))


def test_dwt_options():
    run(DWT, make_args(dwt_level=2))
    run(DWT, make_args(wavelet='haar'))
    m = run(DWT, make_args(dwt_no_decomp=1))
    assert len(m.core.resolution_branches) == 1
    run(DWT, make_args(mr_norm=0))


def test_dwt_perfect_reconstruction():
    d = Decomposition(input_length=96, pred_length=96, wavelet_name='db2', level=1, batch_size=2, channel=3,
                      d_model=8, device=torch.device('cpu'), no_decomposition=False, use_amp=False)
    x = torch.randn(2, 3, 96)
    lo, hi = d.transform(x)
    y = d.inv_transform(lo, hi)
    assert torch.allclose(y[..., -96:], x, atol=1e-4)


def test_cnn_db2_init_reconstructs_interior():
    bank = LearnableFilterBank(4, 'db2')
    x = torch.randn(2, 3, 96)
    lo, hi = bank.transform(x)
    y = bank.inv_transform(lo, hi)
    assert y.shape == x.shape
    # orthogonal filters reconstruct exactly away from the zero-padded edges
    assert torch.allclose(y[..., 4:-4], x[..., 4:-4], atol=1e-5)


def test_cnn_filters_learn_and_freeze():
    m = CNN.Model(make_args())
    assert m.bank.analysis.weight.requires_grad
    m = CNN.Model(make_args(cnn_freeze=1))
    assert not m.bank.analysis.weight.requires_grad
    run(CNN, make_args(cnn_init='random'))


def test_backward():
    # every backbone: with the learnable CNN filters the backbone input requires grad, so an in-place
    # normalisation inside a backbone (iTransformer's `x_enc /= stdev`) breaks backward
    for mod in (DWT, CNN):
        for bb in BACKBONES:
            args = make_args(backbone_model=bb)
            m = mod.Model(args)
            x = torch.randn(args.batch_size, args.seq_len, args.enc_in)
            loss = m(x, None, None, None).pow(2).mean()
            loss.backward()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
