"""Graph spec validation and shape inference (layers/graph_spec.py). No torch.

    python -m pytest tests/test_graph_spec.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from layers import graph_spec as gs  # noqa: E402
from graphs import G, bb, line, split  # noqa: E402


def out_shape(graph, P=96, L=96, C=7, ms=False):
    spec = gs.clean(graph)
    shapes = gs.infer(spec, L, C, P, ms)
    src, port = spec['nodes'][-1]['in']['x']
    return shapes[src][port]['dims']


class SpecTest(unittest.TestCase):
    def test_standard_graphs_map_to_wrappers(self):
        cases = [(line(bb()), 'base'), (line('norm', bb(), 'denorm'), 'norm'), (split(views=True), 'dwt'),
                 (split(norm=False), 'dwt_nonorm'), (split('cnn'), 'cnn'),
                 (split('cnn', op_p={'kernel': 6, 'init': 'random', 'freeze': '是'}), 'cnn_rand')]
        for g, variant in cases:
            st = gs.standard(gs.clean(g))
            self.assertEqual(st and st['variant'], variant)
        st = gs.standard(gs.clean(split(op_p={'wavelet': 'haar', 'level': 1})))
        self.assertEqual(st['wavelet'], 'haar')
        st = gs.standard(gs.clean(split('cnn', op_p={'kernel': 6, 'init': 'random', 'freeze': '是'})))
        self.assertEqual((st['cnn_kernel'], st['cnn_freeze']), (6, True))

    def test_other_graphs_need_graph_model(self):
        for g in [split(models=('DLinear', 'TSMixer')), split('cnn', norm=False), line(('crop', {'n': 48}), bb()),
                  line('norm', bb(out=96), 'denorm'), line(bb(), 'norm', 'denorm')]:
            self.assertIsNone(gs.standard(gs.clean(g)))

    def test_spec_ignores_layout_and_views(self):
        a, b = split(), split(views=True)
        for n in b['nodes']:
            n['x'] = 123
        self.assertEqual(gs.spec_hash(gs.clean(a)), gs.spec_hash(gs.clean(b)))
        self.assertNotEqual(gs.spec_hash(gs.clean(a)), gs.spec_hash(gs.clean(split(models=('DLinear', 'TSMixer')))))

    def test_shapes(self):
        self.assertEqual(out_shape(split()), (96, 7))
        self.assertEqual(out_shape(split(), P=192), (192, 7))
        self.assertEqual(out_shape(line(('crop', {'n': 96}), 'norm', bb(), 'denorm'), L=336), (96, 7))
        self.assertEqual(out_shape(line(bb(), ('patch', {'len': 16, 'stride': 8}), ('flathead', {'h': 'auto'}))), (96, 7))
        self.assertEqual(out_shape(line(bb(), 'transpose', 'transpose')), (96, 7))
        self.assertEqual(out_shape(line(bb(), ('chsel', {'idx': -1})), ms=True), (96, 1))
        self.assertEqual(out_shape(line(('tproj', {'n': 50}), bb())), (96, 7))

    def test_nested_transforms(self):
        g = G()
        d = g.add('dataset', data='ETTh1', seq_len=96, pred=[96], features='M')
        c = g.chain(d, 'norm', ('cnn', {'kernel': 4, 'init': 'db2'}))
        w = g.link(c, g.add('dwt', wavelet='db4', level=1), ap='a')
        iw = g.add('idwt')
        for port in 'ad':
            g.link(g.link(w, g.add(*bb()), ap=port), iw, bp=port)
        ic = g.add('icnn')
        g.link(iw, ic, bp='a')
        g.link(g.link(c, g.add(*bb('TSMixer')), ap='d'), ic, bp='d')
        g.chain(ic, 'denorm', 'trainer')
        for P in (96, 192, 336, 720):
            self.assertEqual(out_shape(g.graph(), P=P), (P, 7))

    def test_denorm_follows_channel_selection(self):
        spec = gs.clean(line('norm', bb(), ('chsel', {'idx': -1}), 'denorm'))
        sh = gs.infer(spec, 96, 7, 96, ms=True)
        chsel = next(n for n in spec['nodes'] if n['type'] == 'chsel')['id']
        self.assertEqual(sh[chsel]['x']['norms'][0][1], (6,))

    def test_errors(self):
        bad = [
            line(bb(), 'denorm'),                                   # denorm without norm
            line('norm', bb()),                                     # trainer still normalised
            line(bb(out=96)),                                       # fine for 96 ...
            split(seq_len=95, op_p={'wavelet': 'db2', 'level': 1}),  # ok input; checked below with P=97
        ]
        with self.assertRaisesRegex(gs.SpecError, '沒有對應'):
            out_shape(bad[0])
        with self.assertRaisesRegex(gs.SpecError, '正規化'):
            out_shape(bad[1])
        with self.assertRaisesRegex(gs.SpecError, 'pred_len=192'):
            gs.check(gs.clean(bad[2]), 96, 7, [96, 192])
        with self.assertRaisesRegex(gs.SpecError, 'T=97'):
            out_shape(bad[3], P=97)                                  # idwt gives 98: needs a crop
        with self.assertRaisesRegex(gs.SpecError, '迴圈'):
            g = G()
            a, b = g.add('norm'), g.add('denorm')
            g.link(a, b)
            g.link(b, a)
            g.link(b, g.add('trainer'))
            gs.clean(g.graph())
        with self.assertRaisesRegex(gs.SpecError, '同一個'):
            g = G()
            d = g.add('dataset', data='ETTh1', seq_len=96)
            w1, w2, iw = g.add('dwt', wavelet='db2'), g.add('dwt', wavelet='db2'), g.add('idwt')
            g.link(d, w1)
            g.link(d, w2)
            g.link(g.link(w1, g.add(*bb()), ap='a'), iw, bp='a')
            g.link(g.link(w2, g.add(*bb()), ap='d'), iw, bp='d')
            g.chain(iw, 'trainer')
            out_shape(g.graph())
        for g in [line(bb('Evil')), line(('crop', {'n': '9; rm'}), bb()), line(bb(), ('chsel', {'idx': 7})),
                  split('cnn', op_p={'kernel': 6, 'init': 'db2'}), line(('patch', {'len': 16, 'stride': 8}), bb()),
                  line(bb(), ('crop', {'n': 200})), {'nodes': [], 'edges': []}, 'not json']:
            with self.assertRaises(gs.SpecError, msg=str(g)[:80]):
                gs.check(gs.clean(g), 96, 7, [96])

    def test_load_round_trip(self):
        import json
        import tempfile
        spec = gs.clean(split(models=('DLinear', 'TSMixer')))
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            json.dump(spec, f)
        try:
            self.assertEqual(gs.load(f.name), spec)
        finally:
            os.unlink(f.name)


if __name__ == '__main__':
    unittest.main()
