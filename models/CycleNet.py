"""CycleNet (Lin et al., NeurIPS 2024): residual cycle forecasting.

Ported from the authors' code, https://github.com/ACAT-SCUT/CycleNet (Apache-2.0), commit d807e51.
A learnable cycle Q (cycle x channels) is removed from the input and added back to the forecast; the
residual is forecast by a linear layer or a two-layer MLP shared by all channels.
Needs --cycle > 0: the data loader then appends (row % cycle) to the time marks (data_loader.add_cycle_index).
"""
import torch
import torch.nn as nn


class RecurrentCycle(nn.Module):
    def __init__(self, cycle_len, channel_size):
        super().__init__()
        self.cycle_len = cycle_len
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len
        return self.data[gather_index]


def cycle_start(x_mark_enc, seq_len, cycle):
    """Index the authors' loader hands the model: the cycle position of the first forecast step."""
    if x_mark_enc is None:
        raise ValueError('CycleNet/TQNet need --cycle > 0 so that the loader adds the cycle index')
    return (x_mark_enc[:, 0, -1].round().long() + seq_len) % cycle


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        assert configs.cycle > 0, 'CycleNet needs --cycle (e.g. 24 for hourly data)'
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.cycle_len = configs.cycle
        self.use_revin = configs.use_revin
        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=configs.enc_in)
        if configs.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        else:
            self.model = nn.Sequential(nn.Linear(self.seq_len, configs.d_model), nn.ReLU(),
                                       nn.Linear(configs.d_model, self.pred_len))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        cycle_index = cycle_start(x_mark_enc, self.seq_len, self.cycle_len)
        x = x_enc
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)
        x = x - self.cycleQueue(cycle_index, self.seq_len)
        y = self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
        y = y + self.cycleQueue((cycle_index + self.seq_len) % self.cycle_len, self.pred_len)
        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean
        return y
