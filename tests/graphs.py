"""Small builder for GUI-style graphs, shared by the graph tests."""


class G:
    def __init__(self):
        self.nodes, self.edges = [], []

    def add(self, type, p=None, **kw):
        nid = f'g{len(self.nodes)}'
        self.nodes.append({'id': nid, 'type': type, 'x': 0, 'y': 0, 'p': dict(p or {}, **kw)})
        return nid

    def link(self, a, b, ap='x', bp='x'):
        self.edges.append({'a': a, 'ap': ap, 'b': b, 'bp': bp})
        return b

    def chain(self, src, *specs):
        """Append single-input nodes after `src`; each spec is a type or (type, params)."""
        for s in specs:
            t, p = (s, {}) if isinstance(s, str) else s
            src = self.link(src, self.add(t, p))
        return src

    def graph(self):
        return {'nodes': self.nodes, 'edges': self.edges}


TRAINER = ('trainer', {'epochs': 1, 'bs': 32, 'lr': 0.0001, 'patience': 3, 'seeds': '2021'})


def bb(model='DLinear', **p):
    return ('backbone', dict(dict(model=model, d_model=512, e_layers=2, out='auto'), **p))


def split(op='dwt', models=('DLinear', 'DLinear'), norm=True, seq_len=96, op_p=None, views=False):
    """dataset -> [norm] -> dwt/cnn -> one backbone per band -> idwt/icnn -> [denorm] -> trainer."""
    g = G()
    d = g.add('dataset', data='ETTh1', seq_len=seq_len, pred=[96], features='M')
    x = g.chain(d, 'norm') if norm else d
    s = g.link(x, g.add(op, **(op_p or ({'wavelet': 'db2', 'level': 1} if op == 'dwt' else {'kernel': 4, 'init': 'db2', 'freeze': '否'}))))
    r = g.add('i' + op)
    for port, m in zip('ad', models):
        g.link(g.link(s, g.add(*bb(m)), ap=port), r, bp=port)
    y = g.chain(r, 'denorm') if norm else r
    tr = g.chain(y, TRAINER)
    if views:
        g.link(d, g.add('wavview'))
        g.link(tr, g.add('results'), 'r', 'r')
    return g.graph()


def line(*specs, seq_len=96):
    """dataset -> specs... -> trainer."""
    g = G()
    d = g.add('dataset', data='ETTh1', seq_len=seq_len, pred=[96], features='M')
    g.chain(d, *specs, TRAINER)
    return g.graph()
