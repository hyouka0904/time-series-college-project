"""xPatch (Stitsyuk & Choi, AAAI 2025): dual-stream forecasting with exponential decomposition.

Ported from the authors' code, https://github.com/stitsyuk/xPatch (Apache-2.0), commit d12eeca.
RevIN (affine), then an EMA (or DEMA) split into seasonal and trend parts; the seasonal part goes
through a patch CNN stream, the trend through an MLP stream, and a linear layer merges them. The
authors train with an arctan-weighted MAE and a sigmoid learning-rate schedule:
--loss MAE --loss_weight arctan --lradj sigmoid.
Changes: the EMA weights and DEMA factors follow the input's device instead of being fixed to CUDA.
"""
import torch
import torch.nn as nn

from layers.StandardNorm import Normalize


class EMA(nn.Module):
    """Exponential moving average along time, computed with one cumulative sum."""

    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        _, t, _ = x.shape
        powers = torch.flip(torch.arange(t, dtype=torch.double, device=x.device), dims=(0,))
        weights = torch.pow((1 - self.alpha), powers)
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        x = torch.cumsum(x * weights.reshape(1, t, 1), dim=1)
        return torch.div(x, divisor.reshape(1, t, 1)).to(torch.float32)


class DEMA(nn.Module):
    """Double exponential moving average (Holt's linear trend)."""

    def __init__(self, alpha, beta):
        super().__init__()
        self.alpha, self.beta = alpha, beta

    def forward(self, x):
        s_prev = x[:, 0, :]
        b = x[:, 1, :] - s_prev
        res = [s_prev.unsqueeze(1)]
        for t in range(1, x.shape[1]):
            s = self.alpha * x[:, t, :] + (1 - self.alpha) * (s_prev + b)
            b = self.beta * (s - s_prev) + (1 - self.beta) * b
            s_prev = s
            res.append(s.unsqueeze(1))
        return torch.cat(res, dim=1)


class Network(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len, stride, padding_patch):
        super().__init__()
        self.pred_len = pred_len
        # non-linear stream (seasonal part)
        self.patch_len, self.stride, self.padding_patch = patch_len, stride, padding_patch
        self.dim = patch_len * patch_len
        self.patch_num = (seq_len - patch_len) // stride + 1
        if padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            self.patch_num += 1
        self.fc1 = nn.Linear(patch_len, self.dim)
        self.gelu1 = nn.GELU()
        self.bn1 = nn.BatchNorm1d(self.patch_num)
        self.conv1 = nn.Conv1d(self.patch_num, self.patch_num, patch_len, patch_len, groups=self.patch_num)
        self.gelu2 = nn.GELU()
        self.bn2 = nn.BatchNorm1d(self.patch_num)
        self.fc2 = nn.Linear(self.dim, patch_len)
        self.conv2 = nn.Conv1d(self.patch_num, self.patch_num, 1, 1)
        self.gelu3 = nn.GELU()
        self.bn3 = nn.BatchNorm1d(self.patch_num)
        self.flatten1 = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(self.patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)
        # linear stream (trend part)
        self.fc5 = nn.Linear(seq_len, pred_len * 4)
        self.avgpool1 = nn.AvgPool1d(kernel_size=2)
        self.ln1 = nn.LayerNorm(pred_len * 2)
        self.fc6 = nn.Linear(pred_len * 2, pred_len)
        self.avgpool2 = nn.AvgPool1d(kernel_size=2)
        self.ln2 = nn.LayerNorm(pred_len // 2)
        self.fc7 = nn.Linear(pred_len // 2, pred_len)
        self.fc8 = nn.Linear(pred_len * 2, pred_len)

    def forward(self, s, t):
        s, t = s.permute(0, 2, 1), t.permute(0, 2, 1)  # [B, C, I]
        B, C, I = s.shape
        s, t = s.reshape(B * C, I), t.reshape(B * C, I)
        if self.padding_patch == 'end':
            s = self.padding_patch_layer(s)
        s = s.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        s = self.bn1(self.gelu1(self.fc1(s)))
        res = s
        s = self.bn2(self.gelu2(self.conv1(s)))
        s = s + self.fc2(res)
        s = self.bn3(self.gelu3(self.conv2(s)))
        s = self.fc4(self.gelu4(self.fc3(self.flatten1(s))))
        t = self.ln1(self.avgpool1(self.fc5(t)))
        t = self.ln2(self.avgpool2(self.fc6(t)))
        t = self.fc7(t)
        x = self.fc8(torch.cat((s, t), dim=1))
        return x.reshape(B, C, self.pred_len).permute(0, 2, 1)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.revin = configs.use_revin
        self.revin_layer = Normalize(configs.enc_in, affine=True, subtract_last=False)
        self.ma_type = configs.ma_type
        if self.ma_type == 'ema':
            self.ma = EMA(configs.xp_alpha)
        elif self.ma_type == 'dema':
            self.ma = DEMA(configs.xp_alpha, configs.xp_beta)
        self.net = Network(configs.seq_len, configs.pred_len, configs.patch_len, configs.stride, configs.padding_patch)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x = x_enc
        if self.revin:
            x = self.revin_layer(x, 'norm')
        if self.ma_type == 'reg':
            x = self.net(x, x)
        else:
            trend = self.ma(x)
            x = self.net(x - trend, trend)
        if self.revin:
            x = self.revin_layer(x, 'denorm')
        return x
