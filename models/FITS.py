"""FITS (Xu et al., ICLR 2024): frequency interpolation with ~10k parameters.

Ported from the authors' code, https://github.com/VEWOXIC/FITS (Apache-2.0), commit d040bb0.
After instance normalisation the rFFT is low-pass filtered to cut_freq bins, a complex linear layer
interpolates them to the longer (seq_len + pred_len) spectrum, and the inverse rFFT gives the
reconstruction of the input followed by the forecast. The training loop keeps the last pred_len steps,
which is the authors' train_mode 1 used in their *_best.sh scripts (train_mode 0, loss on the whole
reconstruction, is not ported). --individual: one layer per channel.
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.individual = configs.individual
        self.channels = configs.enc_in
        cut = configs.cut_freq or int(configs.seq_len // configs.base_T + 1) * configs.H_order + 10
        self.dominance_freq = min(cut, self.seq_len // 2 + 1)
        self.length_ratio = (self.seq_len + self.pred_len) / self.seq_len
        out = int(self.dominance_freq * self.length_ratio)
        if self.individual:
            self.freq_upsampler = nn.ModuleList(
                [nn.Linear(self.dominance_freq, out).to(torch.cfloat) for _ in range(self.channels)])
        else:
            self.freq_upsampler = nn.Linear(self.dominance_freq, out).to(torch.cfloat)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x = x_enc
        x_mean = torch.mean(x, dim=1, keepdim=True)
        x = x - x_mean
        x_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = x / torch.sqrt(x_var)
        low_specx = torch.fft.rfft(x, dim=1)[:, :self.dominance_freq, :]  # low-pass filter
        if self.individual:
            low_specxy_ = torch.stack([self.freq_upsampler[i](low_specx[:, :, i]) for i in range(self.channels)], -1)
        else:
            low_specxy_ = self.freq_upsampler(low_specx.permute(0, 2, 1)).permute(0, 2, 1)
        low_specxy = torch.zeros([low_specxy_.size(0), int((self.seq_len + self.pred_len) / 2 + 1), low_specxy_.size(2)],
                                 dtype=low_specxy_.dtype, device=low_specxy_.device)
        low_specxy[:, :low_specxy_.size(1), :] = low_specxy_  # zero padding
        low_xy = torch.fft.irfft(low_specxy, dim=1)
        low_xy = low_xy * self.length_ratio  # energy compensation for the length change
        return low_xy * torch.sqrt(x_var) + x_mean  # [B, seq_len + pred_len, C]
