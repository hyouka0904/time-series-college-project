"""TimeBase (Huang et al., ICML 2025): forecasting with a few basis components.

Ported from the authors' code, https://github.com/hqh0728/TimeBase (MIT), commit 369b330.
The series is cut into periods of period_len, each period position is mapped to basis_num coefficients
and expanded to the future periods by two linear layers without activation. During training the
orthogonality penalty on the basis (weight --orthogonal_weight) is left in self.aux_loss, which the
long-term forecasting loop adds to the loss.
"""
import torch
import torch.nn as nn


def cal_orthogonal_loss(matrix):
    gram_matrix = torch.matmul(matrix.transpose(-2, -1), matrix)
    off_diagonal = gram_matrix - torch.diag_embed(torch.diagonal(gram_matrix, dim1=-2, dim2=-1))
    return torch.norm(off_diagonal, dim=(-2, -1)).mean()


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.use_period_norm = configs.use_period_norm
        self.use_orthogonal = configs.use_orthogonal
        self.orthogonal_weight = configs.orthogonal_weight
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.period_len = configs.period_len
        self.basis_num = configs.basis_num
        self.pad_seq_len = 0
        self.seg_num_x = self.seq_len // self.period_len
        self.seg_num_y = self.pred_len // self.period_len
        if self.seq_len > self.seg_num_x * self.period_len:
            self.pad_seq_len = (self.seg_num_x + 1) * self.period_len - self.seq_len
            self.seg_num_x += 1
        if self.pred_len > self.seg_num_y * self.period_len:
            self.seg_num_y += 1
        self.individual = configs.individual
        if self.individual:
            self.ts2basis = nn.ModuleList([nn.Linear(self.seg_num_x, self.basis_num) for _ in range(self.enc_in)])
            self.basis2ts = nn.ModuleList([nn.Linear(self.basis_num, self.seg_num_y) for _ in range(self.enc_in)])
        else:
            self.ts2basis = nn.Linear(self.seg_num_x, self.basis_num)
            self.basis2ts = nn.Linear(self.basis_num, self.seg_num_y)
        self.aux_loss = None

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        b, t, c = x_enc.shape
        x = x_enc.permute(0, 2, 1)  # b c t
        if self.pad_seq_len > 0:
            pad_start = (self.seg_num_x - 1) * self.period_len
            x = torch.cat([x, x[:, :, pad_start - self.pad_seq_len:pad_start]], dim=-1)
        x = x.reshape(b, c, self.seg_num_x, self.period_len).permute(0, 1, 3, 2).reshape(-1, self.period_len, self.seg_num_x)
        if self.use_period_norm:
            mean = torch.mean(x, dim=-1, keepdim=True)
            x = x - mean
        else:
            x = x.reshape(b, c, -1)
            mean = torch.mean(x, dim=-1, keepdim=True)
            x = (x - mean).reshape(-1, self.period_len, self.seg_num_x)
        if self.individual:
            x = x.reshape(b, c, self.period_len, self.seg_num_x)
            x_basis = torch.stack([self.ts2basis[i](x[:, i]) for i in range(c)], 1)
            x = torch.stack([self.basis2ts[i](x_basis[:, i]) for i in range(c)], 1)
            x_basis = x_basis.reshape(-1, self.period_len, self.basis_num)
            x = x.reshape(-1, self.period_len, self.seg_num_y)
        else:
            x_basis = self.ts2basis(x)
            x = self.basis2ts(x_basis)
        if self.use_period_norm:
            x = x + mean
        else:
            x = (x.reshape(b, c, -1) + mean).reshape(-1, self.period_len, self.seg_num_y)
        x = x.reshape(b, c, self.period_len, self.seg_num_y).permute(0, 1, 3, 2).reshape(b, c, -1).permute(0, 2, 1)
        self.aux_loss = (self.orthogonal_weight * cal_orthogonal_loss(x_basis)
                         if self.use_orthogonal and self.training else None)
        return x[:, :self.pred_len, :]
