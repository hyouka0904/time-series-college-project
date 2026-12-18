"""DUET (Qiu et al., KDD 2025): dual clustering for multivariate forecasting.

Ported from the authors' code, https://github.com/decisionintelligence/DUET (MIT), commit dcc6e67;
layers in layers/DUET_layers.py. A mixture of linear experts clusters the temporal patterns of each
channel into a d_model feature; a channel transformer whose attention mask comes from a learned
frequency-domain distance mixes related channels; a linear head gives the forecast. During training the
experts' load-balancing loss is left in self.aux_loss for the training loop. TFB trains it with a
Huber loss (delta 0.5) and --lradj type3: --loss Huber.
"""
import torch
import torch.nn as nn
from einops import rearrange

from layers.DUET_layers import LinearExtractorCluster, MahalanobisMask, MaskedFullAttention
from layers.SelfAttention_Family import AttentionLayer
from layers.Transformer_EncDec import Encoder, EncoderLayer


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.cluster = LinearExtractorCluster(configs)
        self.CI = configs.CI
        self.n_vars = configs.enc_in
        self.pred_len = configs.pred_len
        self.mask_generator = MahalanobisMask(configs.seq_len)
        self.Channel_transformer = Encoder(
            [EncoderLayer(AttentionLayer(MaskedFullAttention(True, attention_dropout=configs.dropout),
                                         configs.d_model, configs.n_heads),
                          configs.d_model, configs.d_ff, dropout=configs.dropout, activation=configs.activation)
             for _ in range(configs.e_layers)],
            norm_layer=nn.LayerNorm(configs.d_model))
        self.linear_head = nn.Sequential(nn.Linear(configs.d_model, configs.pred_len), nn.Dropout(configs.fc_dropout))
        self.aux_loss = None

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        x = x_enc
        if self.CI:
            out, importance = self.cluster(rearrange(x, "b l n -> (b n) l 1"))
            temporal_feature = rearrange(out, "(b n) l 1 -> b l n", b=x.shape[0])
        else:
            temporal_feature, importance = self.cluster(x)
        temporal_feature = rearrange(temporal_feature, "b d n -> b n d")
        if self.n_vars > 1:
            channel_mask = self.mask_generator(rearrange(x, "b l n -> b n l"))
            feature, _ = self.Channel_transformer(temporal_feature, attn_mask=channel_mask)
            output = self.linear_head(feature)
        else:
            output = self.linear_head(temporal_feature)
        output = self.cluster.revin(rearrange(output, "b n d -> b d n"), "denorm")
        self.aux_loss = importance.sum() if self.training else None
        return output
