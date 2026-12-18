"""SparseTSF (Lin et al., ICML 2024 oral): cross-period sparse forecasting with ~1k parameters.

Ported from the authors' code, https://github.com/lss-1138/SparseTSF (Apache-2.0), commit 956823c.
The input (minus its mean) is smoothed by a period-wide convolution, split into period_len interleaved
sub-series, each forecast by one shared linear layer (or MLP). seq_len and pred_len must be multiples of
--period_len.
"""
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.model_type = configs.model_type
        assert self.seq_len % self.period_len == 0 and self.pred_len % self.period_len == 0, \
            'SparseTSF: seq_len and pred_len must be multiples of --period_len'
        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1 + 2 * (self.period_len // 2),
                                stride=1, padding=self.period_len // 2, padding_mode="zeros", bias=False)
        if self.model_type == 'linear':
            self.linear = nn.Linear(self.seg_num_x, self.seg_num_y, bias=False)
        else:
            self.mlp = nn.Sequential(nn.Linear(self.seg_num_x, configs.d_model), nn.ReLU(),
                                     nn.Linear(configs.d_model, self.seg_num_y))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x = x_enc
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1).unsqueeze(1)
        x = (x - seq_mean).permute(0, 2, 1)
        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x
        x = x.reshape(-1, self.seg_num_x, self.period_len).permute(0, 2, 1)
        y = self.linear(x) if self.model_type == 'linear' else self.mlp(x)
        y = y.permute(0, 2, 1).reshape(batch_size, self.enc_in, self.pred_len)
        return y.permute(0, 2, 1) + seq_mean
