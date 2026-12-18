"""TimeBridge (Liu et al., ICML 2025): non-stationarity matters for long-term forecasting.

Ported from the authors' code, https://github.com/Hank0626/TimeBridge (MIT), commit 0f9a83f; layers in
layers/TimeBridge_layers.py. Channels and time marks are cut into patches of --period; integrated
attention models each channel over time with stationarised queries/keys, patch sampling reduces the
patches to --num_p, cointegrated attention mixes channels. The authors train with a time + frequency
MAE and validate with MSE: --loss TFMAE --tf_alpha 0.35 --vali_loss MSE.
"""
import torch
import torch.nn as nn

from layers.TimeBridge_layers import AttnMixer, ResAttention, TSEncoder, IntAttention, PatchSampling, CointAttention

N_MARKS = {'h': 4, 't': 5, 's': 6, 'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}


class PatchEmbed(nn.Module):
    def __init__(self, configs, num_p):
        super().__init__()
        self.num_p = num_p
        self.patch = configs.seq_len // num_p
        self.proj = nn.Sequential(nn.Linear(self.patch, configs.d_model, False), nn.Dropout(configs.dropout))

    def forward(self, x, x_mark):
        x = torch.cat([x, x_mark], dim=-1).transpose(-1, -2)
        return self.proj(x.reshape(*x.shape[:-1], self.num_p, self.patch))


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.c_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.n_marks = N_MARKS.get(configs.freq.lower()[-1], 4) if configs.embed == 'timeF' else 4
        self.num_p = self.seq_len // configs.period
        num_p = configs.num_p or self.num_p
        self.embedding = PatchEmbed(configs, num_p=self.num_p)

        def mixer():
            return AttnMixer(ResAttention(attention_dropout=configs.attn_dropout), configs.d_model, configs.n_heads)

        layers = [IntAttention(mixer(), configs.d_model, configs.d_ff, dropout=configs.dropout,
                               stable_len=configs.stable_len, activation=configs.activation, stable=True)
                  for _ in range(configs.ia_layers)]
        layers += [PatchSampling(mixer(), configs.d_model, configs.d_ff, in_p=self.num_p if i == 0 else num_p,
                                 out_p=num_p, dropout=configs.dropout, activation=configs.activation)
                   for i in range(configs.pd_layers)]
        layers += [CointAttention(mixer(), configs.d_model, configs.d_ff, dropout=configs.dropout,
                                  activation=configs.activation, n_tokens=self.c_in + self.n_marks)
                   for _ in range(configs.ca_layers)]
        self.encoder = TSEncoder(layers)
        out_p = self.num_p if configs.pd_layers == 0 else num_p
        self.decoder = nn.Sequential(nn.Flatten(start_dim=-2), nn.Linear(out_p * configs.d_model, configs.pred_len, bias=False))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if x_mark_enc is None:
            x_mark_enc = torch.zeros((*x_enc.shape[:-1], self.n_marks), device=x_enc.device)
        mean, std = x_enc.mean(1, keepdim=True).detach(), x_enc.std(1, keepdim=True).detach()
        x = (x_enc - mean) / (std + 1e-5)
        enc_out = self.encoder(self.embedding(x, x_mark_enc))[:, :self.c_in, ...]
        dec_out = self.decoder(enc_out).transpose(-1, -2)
        return (dec_out * std + mean)[:, -self.pred_len:, :]
