"""
Learnable two-branch convolutional front end: the CNN counterpart of models/DWT.py.

The fixed wavelet filters of a one-level DWT are replaced by learnable ones:
  analysis : Conv1d(1 -> 2, kernel=k, stride=2)          low-pass / high-pass, down-sampled by 2
  branches : one backbone per sub-band (same as the DWT wrapper)
  synthesis: ConvTranspose1d(1 -> 1, kernel=k, stride=2) per sub-band, summed

The filters are shared across channels (channel-independent, like the DWT), so the only
difference from the DWT wrapper is "fixed wavelet" vs "learned filters".

Arguments (run.py):
  --backbone_model   backbone used in both branches
  --cnn_kernel       even filter length k (default 4, the length of db2)
  --cnn_init         'db2' (start from the db2 filters, i.e. start from the DWT) or 'random'
  --cnn_freeze 1     keep the filters fixed (sanity check: should behave like the DWT wrapper)
  --mr_norm 0/1      instance normalisation around the whole wrapper (default 1)
"""
import math

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.MultiRes_Branch import ResolutionBranch, InstanceNorm, load_backbone


class LearnableFilterBank(nn.Module):

    def __init__(self, kernel_size=4, init='db2', freeze=False):
        super().__init__()
        if kernel_size % 2 or kernel_size < 2:
            raise ValueError('cnn_kernel must be an even number >= 2')
        self.k = kernel_size
        self.pad = (kernel_size - 2) // 2
        self.analysis = nn.Conv1d(1, 2, kernel_size, stride=2, padding=self.pad, bias=False)
        self.synth_lo = nn.ConvTranspose1d(1, 1, kernel_size, stride=2, padding=self.pad, bias=False)
        self.synth_hi = nn.ConvTranspose1d(1, 1, kernel_size, stride=2, padding=self.pad, bias=False)
        if init != 'random':
            self._init_from_wavelet(init)
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def _init_from_wavelet(self, name):
        w = pywt.Wavelet(name)
        if w.dec_len != self.k:
            raise ValueError(f'wavelet {name} has filter length {w.dec_len}, but cnn_kernel={self.k}')
        # Conv1d is a correlation, so the decomposition filters are flipped.
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32)
        rec_lo = torch.tensor(w.rec_lo, dtype=torch.float32)
        rec_hi = torch.tensor(w.rec_hi, dtype=torch.float32)
        with torch.no_grad():
            self.analysis.weight.copy_(torch.stack([dec_lo, dec_hi]).unsqueeze(1))
            self.synth_lo.weight.copy_(rec_lo.view(1, 1, -1))
            self.synth_hi.weight.copy_(rec_hi.view(1, 1, -1))

    @staticmethod
    def band_length(length):
        return math.ceil(length / 2)

    def transform(self, x):
        # x: [B, C, L] -> two sub-bands [B, C, ceil(L/2)]
        B, C, L = x.shape
        if L % 2:
            x = F.pad(x, (1, 0), mode='replicate')  # keep the newest sample aligned
        z = self.analysis(x.reshape(B * C, 1, -1))
        lo, hi = z[:, 0], z[:, 1]
        return lo.reshape(B, C, -1), hi.reshape(B, C, -1)

    def inv_transform(self, lo, hi):
        # [B, C, n] x2 -> [B, C, 2n]
        B, C, n = lo.shape
        y = self.synth_lo(lo.reshape(B * C, 1, n)) + self.synth_hi(hi.reshape(B * C, 1, n))
        return y.reshape(B, C, -1)


class Model(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.task_name = args.task_name
        self.use_norm = bool(getattr(args, 'mr_norm', 1))
        self.norm = InstanceNorm()
        self.bank = LearnableFilterBank(kernel_size=getattr(args, 'cnn_kernel', 4),
                                        init=getattr(args, 'cnn_init', 'db2'),
                                        freeze=bool(getattr(args, 'cnn_freeze', 0)))
        in_len = LearnableFilterBank.band_length(args.seq_len)
        out_len = LearnableFilterBank.band_length(args.pred_len)
        backbone = load_backbone(args.backbone_model)
        self.branches = nn.ModuleList([ResolutionBranch(args, in_len, out_len, backbone) for _ in range(2)])

    def forecast(self, x_enc):
        if self.use_norm:
            x_enc = self.norm.norm(x_enc)
        lo, hi = self.bank.transform(x_enc.transpose(1, 2))
        y = self.bank.inv_transform(self.branches[0](lo), self.branches[1](hi))
        pred = y[:, :, :self.args.pred_len].transpose(1, 2)[:, :, -self.args.c_out:]
        if self.use_norm:
            pred = self.norm.denorm(pred, self.args.c_out)
        return pred

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ['long_term_forecast', 'short_term_forecast']:
            return self.forecast(x_enc)
        raise NotImplementedError("Only forecasting tasks are supported for CNN model.")
