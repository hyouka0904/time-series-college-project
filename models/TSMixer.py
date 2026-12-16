from layers.StandardNorm import Normalize
import torch.nn as nn


class TimeFeatureNorm(nn.BatchNorm1d):
    """Independent batch statistics per (time, feature), as in Keras axis=[1, 2]."""

    def forward(self, x):
        flat = x.flatten(1)
        if self.training and x.size(0) == 1:
            # A singleton batch has no variance estimate. Use running statistics.
            out = nn.functional.batch_norm(flat, self.running_mean, self.running_var,
                                           self.weight, self.bias, False, eps=self.eps)
        else:
            out = super().forward(flat)
        return out.reshape_as(x)


class ResBlock(nn.Module):
    def __init__(self, configs):
        super(ResBlock, self).__init__()

        size = configs.seq_len * configs.enc_in
        self.time_norm = TimeFeatureNorm(size, eps=1e-3, momentum=0.01)
        self.feature_norm = TimeFeatureNorm(size, eps=1e-3, momentum=0.01)
        self.temporal = nn.Sequential(
            nn.Linear(configs.seq_len, configs.seq_len),
            nn.ReLU(),
            nn.Dropout(configs.dropout)
        )

        self.channel = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout)
        )

    def forward(self, x):
        # x: [B, L, D]
        x = x + self.temporal(self.time_norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.channel(self.feature_norm(x))

        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.layer = configs.e_layers
        self.model = nn.ModuleList([ResBlock(configs)
                                    for _ in range(configs.e_layers)])
        self.pred_len = configs.pred_len
        self.projection = nn.Linear(configs.seq_len, configs.pred_len)
        # The TSMixer paper applies reversible instance normalisation (RevIN) around the model.
        # --use_norm 0 restores the earlier TSLib behaviour without it.
        self.use_norm = bool(getattr(configs, 'use_norm', 1))

        self.revin = Normalize(configs.enc_in, affine=self.use_norm)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.use_norm:
            x_enc = self.revin(x_enc, "norm")

        # x: [B, L, D]
        for i in range(self.layer):
            x_enc = self.model[i](x_enc)
        enc_out = self.projection(x_enc.transpose(1, 2)).transpose(1, 2)

        if self.use_norm:
            enc_out = self.revin(enc_out, "denorm")
        return enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        else:
            raise ValueError('Only forecast tasks implemented yet')
