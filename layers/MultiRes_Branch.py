"""
Shared pieces for the multi-resolution wrappers (models/DWT.py, models/CNN.py).

A wrapper splits the input into sub-bands, runs one backbone per sub-band
("resolution branch") and reconstructs the forecast from the predicted sub-bands.
"""
from copy import deepcopy
import importlib

import torch
import torch.nn as nn

# Backbones that accept (x_enc, x_mark_enc=None, x_dec, x_mark_dec=None) and return
# [B, pred_len, C] for long-term forecasting.
SUPPORTED_BACKBONES = ('DLinear', 'TSMixer', 'Transformer', 'Autoformer', 'TimeMixer', 'iTransformer',
                       'PatchTST', 'TimesNet')


def load_backbone(name):
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone '{name}'. Supported: {', '.join(SUPPORTED_BACKBONES)}")
    return importlib.import_module(f'models.{name}')


class ResolutionBranch(nn.Module):
    """Runs one backbone on one sub-band: [B, C, L_in] -> [B, C, L_out]."""

    def __init__(self, args, input_seq, pred_seq, backbone_module):
        super().__init__()
        self.args = deepcopy(args)
        self.args.seq_len = input_seq
        self.args.pred_len = pred_seq
        # A sub-band is shorter than the raw input: label_len must fit inside it.
        self.args.label_len = min(args.label_len, input_seq)
        # Every sub-band carries all input channels; MS/S handling happens in the wrapper.
        self.args.c_out = args.enc_in
        self.args.dec_in = args.enc_in
        self.model = backbone_module.Model(self.args).float()

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, L, C]
        B, _, C = x.shape
        label_len = self.args.label_len
        dec_inp = torch.zeros((B, label_len + self.args.pred_len, C), device=x.device, dtype=x.dtype)
        if label_len > 0:
            dec_inp[:, :label_len, :] = x[:, -label_len:, :]
        # Time marks are not passed: they do not line up with down-sampled sub-bands.
        out = self.model(x, None, dec_inp, None)
        return out[:, -self.args.pred_len:, :].transpose(1, 2)  # [B, C, pred_len]


class InstanceNorm(nn.Module):
    """Per-sample, per-channel normalisation (RevIN without affine), as in iTransformer."""

    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps

    def norm(self, x):
        self.means = x.mean(1, keepdim=True).detach()
        x = x - self.means
        self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps)
        return x / self.stdev

    def denorm(self, y, c_out):
        return y * self.stdev[:, :, -c_out:] + self.means[:, :, -c_out:]
