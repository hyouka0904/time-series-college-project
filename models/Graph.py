"""
Graph model: runs a node graph designed in the GUI (gui/static/index.html).

The graph comes as a JSON spec (--graph_spec, written by gui/server.py; format and shape rules in
layers/graph_spec.py). Every node becomes one module, so a graph can mix backbones per sub-band, nest
transforms and use the shape tools:

  norm / denorm   instance normalisation; a denorm undoes the nearest open norm upstream (only the
                  channels a channel selection kept)
  dwt / idwt      one-level DWT (pytorch_wavelets code from WPMixer, as models/DWT.py); idwt uses the
                  wavelet of the dwt its inputs came from
  cnn / icnn      learnable filter bank of models/CNN.py; icnn uses the synthesis filters of its cnn
  backbone        any SUPPORTED_BACKBONES model through ResolutionBranch, with its own d_model, e_layers and
                  channel count; out='auto' predicts the length that matches pred_len on its scale
  transpose, crop (last N steps), tproj (Linear over time), chsel (one channel),
  patch (PatchTST padding + unfold) and flathead (flatten N x Lp, Linear to H)

The model returns the trainer node's input, [B, pred_len, C] (or C=1 for features MS).
"""
from copy import deepcopy

import torch
import torch.nn as nn

from layers import graph_spec
from layers.DWT_Decomposition import DWT1DForward, DWT1DInverse
from layers.MultiRes_Branch import ResolutionBranch, load_backbone
from models.CNN import LearnableFilterBank


class Model(nn.Module):

    def __init__(self, args):
        super().__init__()
        if not getattr(args, 'graph_spec', None):
            raise ValueError('--model Graph needs --graph_spec <file> (written by gui/server.py)')
        self.task_name = args.task_name
        self.spec = graph_spec.load(args.graph_spec)
        C, L, P = args.enc_in, args.seq_len, args.pred_len
        ms = args.features == 'MS'
        self.shapes = graph_spec.infer(self.spec, L, C, P, ms)
        self.eps = 1e-5
        self.mods = nn.ModuleDict()
        self.plan = []  # (node id, type, input refs, extra)
        for n in self.spec['nodes']:
            nid, t, p = n['id'], n['type'], n['p']
            src = {port: tuple(ref) for port, ref in n['in'].items()}
            ins = {port: self.shapes[a][b] for port, (a, b) in src.items()}
            extra = None
            if t == 'dwt':
                self.mods[nid] = DWT1DForward(J=1, wave=p['wavelet'])
            elif t in ('idwt', 'icnn'):
                partner = ins['a']['chain'][-1][1]
                extra = partner
                if t == 'idwt':
                    wave = next(m['p']['wavelet'] for m in self.spec['nodes'] if m['id'] == partner)
                    self.mods[nid] = DWT1DInverse(wave=wave)
            elif t == 'cnn':
                self.mods[nid] = LearnableFilterBank(p['kernel'], p['init'], p['freeze'])
            elif t == 'backbone':
                T, c = ins['x']['dims']
                a = deepcopy(args)
                a.enc_in, a.d_model, a.e_layers = c, p['d_model'], p['e_layers']
                self.mods[nid] = ResolutionBranch(a, T, self.shapes[nid]['x']['dims'][0], load_backbone(p['model']))
            elif t == 'tproj':
                self.mods[nid] = nn.Linear(ins['x']['dims'][0], p['n'])
            elif t == 'patch':
                extra = (p['len'], p['stride'])
                self.mods[nid] = nn.ReplicationPad1d((0, p['stride']))
            elif t == 'flathead':
                _, N, Lp = ins['x']['dims']
                self.mods[nid] = nn.Linear(N * Lp, self.shapes[nid]['x']['dims'][0])
            elif t == 'chsel':
                extra = p['idx'] % ins['x']['dims'][1]
            elif t == 'crop':
                extra = p['n']
            elif t == 'denorm':
                extra = ins['x']['norms'][-1]  # (norm id, channel map)
            self.plan.append((nid, t, src, extra))
        self._check(args)

    def _check(self, args):
        """One dummy forward so a backbone that cannot handle its sub-band length fails here, clearly."""
        a, b = self.plan[-1][2]['x']
        want = tuple(self.shapes[a][b]['dims'])
        self.eval()  # keep batch-norm statistics untouched
        with torch.no_grad():
            y = self.forecast(torch.zeros(2, args.seq_len, args.enc_in))
        self.train()
        if tuple(y.shape[1:]) != want:
            raise RuntimeError(f'Graph: output {tuple(y.shape)} does not match the spec (expected [B, {want[0]}, {want[1]}])')

    def forecast(self, x_enc):
        vals, stats = {}, {}
        for nid, t, src, extra in self.plan:
            x = None if t == 'dataset' else vals[src.get('x', src.get('a'))]
            if t == 'dataset':
                out = {'x': x_enc}
            elif t == 'norm':
                mean = x.mean(1, keepdim=True).detach()
                std = torch.sqrt(torch.var(x - mean, dim=1, keepdim=True, unbiased=False) + self.eps)
                stats[nid] = (mean, std)
                out = {'x': (x - mean) / std}
            elif t == 'denorm':
                mean, std = stats[extra[0]]
                cm = list(extra[1])
                out = {'x': x * std[:, :, cm] + mean[:, :, cm]}
            elif t == 'dwt':
                lo, hi = self.mods[nid](x.transpose(1, 2))
                out = {'a': lo.transpose(1, 2), 'd': hi[0].transpose(1, 2)}
            elif t == 'cnn':
                lo, hi = self.mods[nid].transform(x.transpose(1, 2))
                out = {'a': lo.transpose(1, 2), 'd': hi.transpose(1, 2)}
            elif t in ('idwt', 'icnn'):
                a, d = vals[src['a']].transpose(1, 2), vals[src['d']].transpose(1, 2)
                y = self.mods[nid]((a, [d])) if t == 'idwt' else self.mods[extra].inv_transform(a, d)
                out = {'x': y.transpose(1, 2)}
            elif t == 'backbone':
                out = {'x': self.mods[nid](x.transpose(1, 2)).transpose(1, 2)}
            elif t == 'transpose':
                out = {'x': x.transpose(1, 2)}
            elif t == 'crop':
                out = {'x': x[:, -extra:, :]}
            elif t == 'tproj':
                out = {'x': self.mods[nid](x.transpose(1, 2)).transpose(1, 2)}
            elif t == 'chsel':
                out = {'x': x[:, :, extra:extra + 1]}
            elif t == 'patch':
                lp, stride = extra
                out = {'x': self.mods[nid](x.transpose(1, 2)).unfold(-1, lp, stride)}  # [B, C, N, Lp]
            elif t == 'flathead':
                out = {'x': self.mods[nid](x.flatten(-2)).transpose(1, 2)}
            else:  # trainer
                return x
            vals.update({(nid, port): v for port, v in out.items()})
        raise RuntimeError('Graph: spec has no trainer node')

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc)
        raise NotImplementedError('Only forecasting tasks are supported for the Graph model.')
