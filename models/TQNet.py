"""TQNet (Lin et al., ICML 2025): temporal query network.

Ported from the authors' code, https://github.com/ACAT-SCUT/TQNet (Apache-2.0), commit 15e19cb.
Periodically shifted learnable queries (cycle x channels) attend over the channels' input series; the
result is added to the input and mapped to the horizon by an MLP with a residual connection.
Needs --cycle > 0 (see models/CycleNet.py); seq_len must be divisible by the 4 attention heads.
"""
import torch
import torch.nn as nn

from models.CycleNet import cycle_start


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        assert configs.cycle > 0, 'TQNet needs --cycle (e.g. 24 for hourly data)'
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.cycle_len = configs.cycle
        self.use_revin = configs.use_revin
        d_model = configs.d_model
        self.temporalQuery = nn.Parameter(torch.zeros(self.cycle_len, configs.enc_in), requires_grad=True)
        self.channelAggregator = nn.MultiheadAttention(embed_dim=self.seq_len, num_heads=4, batch_first=True,
                                                       dropout=0.5)
        self.input_proj = nn.Linear(self.seq_len, d_model)
        self.model = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU())
        self.output_proj = nn.Sequential(nn.Dropout(configs.dropout), nn.Linear(d_model, self.pred_len))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        cycle_index = cycle_start(x_mark_enc, self.seq_len, self.cycle_len)
        x = x_enc
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)
        x_input = x.permute(0, 2, 1)  # b, c, s
        gather_index = (cycle_index.view(-1, 1)
                        + torch.arange(self.seq_len, device=x.device).view(1, -1)) % self.cycle_len
        query_input = self.temporalQuery[gather_index].permute(0, 2, 1)  # b, c, s
        channel_information = self.channelAggregator(query=query_input, key=x_input, value=x_input)[0]
        inp = self.input_proj(x_input + channel_information)
        hidden = self.model(inp)
        output = self.output_proj(hidden + inp).permute(0, 2, 1)
        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean
        return output
