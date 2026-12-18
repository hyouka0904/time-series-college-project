"""Layers of TimeBridge, from the authors' code https://github.com/Hank0626/TimeBridge (MIT), commit 0f9a83f.

Changes: the attention heat-map plotting is dropped; the channel padding of the cointegrated attention
uses the real number of time-mark channels instead of a fixed 4.
"""
import copy
import math
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class AttnMixer(nn.Module):
    """Multi-head projection around an attention kernel (TSMixer in the authors' code)."""

    def __init__(self, attention, d_model, n_heads):
        super().__init__()
        self.attention = attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.n_heads = n_heads

    def forward(self, q, k, v):
        B, L, _ = q.shape
        _, S, _ = k.shape
        H = self.n_heads
        q = self.q_proj(q).reshape(B, L, H, -1)
        k = self.k_proj(k).reshape(B, S, H, -1)
        v = self.v_proj(v).reshape(B, S, H, -1)
        out, attn = self.attention(q, k, v)
        return self.out(out.view(B, L, -1)), attn


class ResAttention(nn.Module):
    def __init__(self, attention_dropout=0.1, scale=None):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        scale = self.scale or 1. / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        return V.contiguous(), A


class TSEncoder(nn.Module):
    def __init__(self, attn_layers):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)

    def forward(self, x):
        for attn_layer in self.attn_layers:
            x = attn_layer(x)
        return x


def PeriodNorm(x, period_len=6):
    """Subtract a causal moving average of length period_len along the patch axis."""
    if len(x.shape) == 3:
        x = x.unsqueeze(-2)
    b, c, n, t = x.shape
    x_patch = torch.stack([x[..., period_len - 1 - i:-i + t] for i in range(0, period_len)], dim=-1)
    mean = x_patch.mean(4)
    mean = F.pad(mean.reshape(b * c, n, -1), mode='replicate', pad=(period_len - 1, 0)).reshape(b, c, n, -1)
    return (x - mean).squeeze(-2)


class _FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout, activation):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def ffn(self, x):
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.fc1(y)))
        y = self.dropout(self.fc2(y))
        return self.norm2(x + y)


class IntAttention(_FFN):
    """Integrated attention: attention across the patches of each channel, queries/keys made stationary."""

    def __init__(self, attention, d_model, d_ff=None, stable_len=8, dropout=0.1, activation="relu", stable=True):
        super().__init__(d_model, d_ff, dropout, activation)
        self.stable, self.stable_len, self.attention = stable, stable_len, attention

    def forward(self, x):
        b, c, n, d = x.shape
        new_x = x.reshape(-1, n, d)
        qk = new_x
        if self.stable:
            with torch.no_grad():
                qk = PeriodNorm(new_x, self.stable_len)
        new_x = self.attention(qk, qk, new_x)[0].reshape(b, c, n, d)
        return self.ffn(x + self.dropout(new_x))


class PatchSampling(_FFN):
    """Down-sample in_p patches to out_p with a 1x1 convolution and attention."""

    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu", in_p=30, out_p=4):
        super().__init__(d_model, d_ff, dropout, activation)
        self.attention = attention
        self.conv1 = nn.Conv1d(in_p, out_p, 1, 1, 0, bias=False)
        self.conv2 = nn.Conv1d(out_p + 1, out_p, 1, 1, 0, bias=False)

    def forward(self, x):
        b, c, n, d = x.shape
        x = x.reshape(-1, n, d)
        new_x = self.conv1(x)
        new_x = self.conv2(torch.cat([new_x, x.mean(-2, keepdim=True)], dim=-2)) + new_x
        new_x = self.attention(new_x, x, x)[0] + self.dropout(new_x)
        return self.ffn(new_x.reshape(b, c, -1, d))


class CointAttention(_FFN):
    """Cointegrated attention across channels (plus time-mark channels), axial over a square grid."""

    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu", n_tokens=None):
        super().__init__(d_model, d_ff, dropout, activation)
        self.attention1 = attention
        self.attention2 = copy.deepcopy(attention)
        self.num_rc = math.ceil(n_tokens ** 0.5)
        self.pad_ch = nn.ConstantPad1d((0, self.num_rc ** 2 - n_tokens), 0)

    def forward(self, x):
        b, c, n, d = x.shape
        new_x = rearrange(x, 'b c n d -> (b n) c d')
        new_x = self.pad_ch(new_x.transpose(-1, -2)).transpose(-1, -2).reshape(-1, self.num_rc, d)
        new_x = self.attention1(new_x, new_x, new_x)[0]
        new_x = rearrange(new_x, '(b r) c d -> (b c) r d', r=self.num_rc)
        new_x = self.attention2(new_x, new_x, new_x)[0] + new_x
        new_x = rearrange(new_x, '(b n c) r d -> b (r c) n d', b=b, n=n)[:, :c, ...]
        return self.ffn(x + self.dropout(new_x))
