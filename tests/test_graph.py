"""Graph model (models/Graph.py) on GUI-style graphs. CPU, synthetic data.

    python -m pytest tests/test_graph.py -q
"""
import json
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from graphs import G, bb, line, split  # noqa: E402
from layers import graph_spec  # noqa: E402
from layers.MultiRes_Branch import SUPPORTED_BACKBONES  # noqa: E402
from models import DWT, Graph  # noqa: E402
from test_multires import make_args  # noqa: E402


def build(graph, **kw):
    spec = graph_spec.clean(graph)
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(spec, f)
    try:
        return Graph.Model(make_args(graph_spec=f.name, features=kw.pop('features', 'M'), **kw))
    finally:
        os.unlink(f.name)


def forward(m, B=4, L=96, C=7, x=None):
    x = torch.randn(B, L, C) if x is None else x
    y = m(x, None, None, None)
    assert torch.isfinite(y).all()
    return y


def test_backbone_list_matches():
    assert tuple(SUPPORTED_BACKBONES) == graph_spec.BACKBONES


def test_mixed_backbones_per_band():
    m = build(split(models=('DLinear', 'TSMixer')))
    assert forward(m).shape == (4, 96, 7)
    kinds = {type(mod.model).__module__ for mod in m.mods.values() if hasattr(mod, 'model')}
    assert kinds == {'models.DLinear', 'models.TSMixer'}
    for P in (192, 336):
        assert forward(build(split(models=('iTransformer', 'Transformer')), pred_len=P)).shape == (4, P, 7)


def test_matches_dwt_wrapper():
    # the standard graph built as a Graph must compute exactly what models/DWT.py computes
    torch.manual_seed(0)
    ref = DWT.Model(make_args()).eval()
    m = build(split()).eval()
    bbs = [k for k, n in zip(m.mods.keys(), m.mods.values()) if hasattr(n, 'model')]
    for k, branch in zip(bbs, ref.core.resolution_branches):
        m.mods[k].load_state_dict(branch.state_dict())
    x = torch.randn(4, 96, 7)
    with torch.no_grad():
        assert torch.allclose(m(x, None, None, None), ref(x, None, None, None), atol=1e-5)


def test_cnn_and_nested():
    assert forward(build(split('cnn', models=('DLinear', 'TSMixer')))).shape == (4, 96, 7)
    g = G()
    d = g.add('dataset', data='ETTh1', seq_len=96)
    c = g.chain(d, 'norm', ('cnn', {'kernel': 4, 'init': 'db2'}))
    w = g.link(c, g.add('dwt', wavelet='db4'), ap='a')
    iw, ic = g.add('idwt'), g.add('icnn')
    for port in 'ad':
        g.link(g.link(w, g.add(*bb()), ap=port), iw, bp=port)
    g.link(iw, ic, bp='a')
    g.link(g.link(c, g.add(*bb('TSMixer')), ap='d'), ic, bp='d')
    g.chain(ic, 'denorm', 'trainer')
    m = build(g.graph())
    assert forward(m).shape == (4, 96, 7)
    # icnn reuses the cnn's synthesis filters: one filter bank only
    assert sum(type(x).__name__ == 'LearnableFilterBank' for x in m.mods.values()) == 1


def test_shape_tools():
    cases = [
        (line(('crop', {'n': 96}), 'norm', bb(), 'denorm'), dict(seq_len=336), 336, 7),
        (line('norm', ('tproj', {'n': 48}), bb(), 'denorm'), {}, 96, 7),
        (line(bb(), ('patch', {'len': 16, 'stride': 8}), ('flathead', {'h': 'auto'})), {}, 96, 7),
        (line('transpose', 'transpose', bb()), {}, 96, 7),
        (line('norm', bb(), ('chsel', {'idx': -1}), 'denorm'), dict(features='MS', c_out=1), 96, 1),
        (line(bb('PatchTST', out=120), ('crop', {'n': 96})), {}, 96, 7),
    ]
    for g, kw, L, C in cases:
        m = build(g, **kw)
        y = forward(m, L=L)
        assert y.shape == (4, 96, C), (g, y.shape)
        y.sum().backward()  # trainable end to end


def test_denorm_uses_selected_channel():
    # after chsel(-1) the denorm must use the statistics of channel 6, not channel 0
    m = build(line('norm', ('chsel', {'idx': -1}), ('crop', {'n': 96}), bb(), 'denorm'), features='MS', c_out=1)
    m.eval()
    x = torch.randn(2, 96, 7) * torch.arange(1, 8) + torch.arange(0, 70, 10)
    with torch.no_grad():
        y = m(x, None, None, None)
    # DLinear on normalised data stays near unit scale, so the output scale comes from channel 6's statistics
    assert abs(y.mean() - x[:, :, 6].mean()) < 3 * x[:, :, 6].std()
    assert abs(y.mean() - x[:, :, 0].mean()) > 20


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
