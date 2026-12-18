"""TimeKAN (Huang et al., ICLR 2025): KAN-based frequency decomposition learning.

Ported from the authors' code, https://github.com/huangst21/TimeKAN (Apache-2.0), commit 3a7c366; it is
built on TSLib layers (embedding, StandardNorm), which are the same here. The input is average-pooled
into down_sampling_layers + 1 levels; FrequencyDecomp turns them into frequency bands by subtracting the
rFFT-interpolated coarser level, FrequencyMixing passes each band through a Chebyshev-KAN plus depthwise
convolution (order rising with the level) and adds the bands back up. Needs --down_sampling_layers >= 1.
The authors train with --lradj TST (one-cycle, --pct_start 0.2).
"""
import torch
import torch.nn as nn

from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize


class ChebyKANLinear(nn.Module):
    """KAN layer with Chebyshev polynomials instead of splines; inputs are squashed into [-1, 1] by tanh."""

    def __init__(self, input_dim, output_dim, degree):
        super().__init__()
        self.inputdim, self.outdim, self.degree = input_dim, output_dim, degree
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))
        self.register_buffer("arange", torch.arange(0, degree + 1, 1))

    def forward(self, x):
        b, c_in = x.shape
        x = x.view((b, c_in, 1)).expand(-1, -1, self.degree + 1)
        x = torch.acos(torch.tanh(torch.tanh(x)))  # tanh twice, as in the authors' code
        x = (x * self.arange).cos()
        y = torch.einsum("bid,iod->bo", x, self.cheby_coeffs)
        return y.view(-1, self.outdim)


class ChebyKANLayer(nn.Module):
    def __init__(self, in_features, out_features, order):
        super().__init__()
        self.fc1 = ChebyKANLinear(in_features, out_features, order)

    def forward(self, x):
        B, N, C = x.shape
        return self.fc1(x.reshape(B * N, C)).reshape(B, N, -1).contiguous()


def frequency_interpolation(x, seq_len, target_len):
    len_ratio = seq_len / target_len
    x_fft = torch.fft.rfft(x, dim=2)
    out_fft = torch.zeros([x_fft.size(0), x_fft.size(1), target_len // 2 + 1], dtype=x_fft.dtype, device=x_fft.device)
    out_fft[:, :, :seq_len // 2 + 1] = x_fft
    return torch.fft.irfft(out_fft, dim=2) * len_ratio


class FrequencyDecomp(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs

    def forward(self, level_list):
        c = self.configs
        rev = level_list[::-1]
        out_low, out_high = rev[0], rev[1]
        out_level_list = [out_low]
        for i in range(len(rev) - 1):
            out_high_res = frequency_interpolation(
                out_low.transpose(1, 2),
                c.seq_len // (c.down_sampling_window ** (c.down_sampling_layers - i)),
                c.seq_len // (c.down_sampling_window ** (c.down_sampling_layers - i - 1))).transpose(1, 2)
            out_high_left = out_high - out_high_res
            out_low = out_high
            if i + 2 <= len(rev) - 1:
                out_high = rev[i + 2]
            out_level_list.append(out_high_left)
        return out_level_list[::-1]


class BasicConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=kernel_size, padding=kernel_size // 2, groups=groups, bias=False)
        self.dropout = nn.Dropout(0.)

    def forward(self, x):
        return self.dropout(self.conv(x.transpose(-1, -2)).transpose(-1, -2))


class M_KAN(nn.Module):
    def __init__(self, d_model, seq_len, order):
        super().__init__()
        self.channel_mixer = nn.Sequential(ChebyKANLayer(d_model, d_model, order))
        self.conv = BasicConv(d_model, d_model, kernel_size=3, groups=d_model)

    def forward(self, x):
        return self.channel_mixer(x) + self.conv(x)


class FrequencyMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        c = self.configs = configs
        self.front_block = M_KAN(c.d_model, c.seq_len // (c.down_sampling_window ** c.down_sampling_layers),
                                 order=c.begin_order)
        self.front_blocks = nn.ModuleList([
            M_KAN(c.d_model, c.seq_len // (c.down_sampling_window ** (c.down_sampling_layers - i - 1)),
                  order=i + c.begin_order + 1)
            for i in range(c.down_sampling_layers)])

    def forward(self, level_list):
        c = self.configs
        rev = level_list[::-1]
        out_low, out_high = rev[0], rev[1]
        out_low = self.front_block(out_low)
        out_level_list = [out_low]
        for i in range(len(rev) - 1):
            out_high = self.front_blocks[i](out_high)
            out_high_res = frequency_interpolation(
                out_low.transpose(1, 2),
                c.seq_len // (c.down_sampling_window ** (c.down_sampling_layers - i)),
                c.seq_len // (c.down_sampling_window ** (c.down_sampling_layers - i - 1))).transpose(1, 2)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(rev) - 1:
                out_high = rev[i + 2]
            out_level_list.append(out_low)
        return out_level_list[::-1]


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        assert configs.down_sampling_layers >= 1, 'TimeKAN needs --down_sampling_layers >= 1'
        self.configs = configs
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.layer = configs.e_layers
        self.res_blocks = nn.ModuleList([FrequencyDecomp(configs) for _ in range(configs.e_layers)])
        self.add_blocks = nn.ModuleList([FrequencyMixing(configs) for _ in range(configs.e_layers)])
        self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq, configs.dropout)
        self.normalize_layers = nn.ModuleList([
            Normalize(configs.enc_in, affine=True, non_norm=configs.use_norm == 0)
            for _ in range(configs.down_sampling_layers + 1)])
        self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
        self.predict_layer = nn.Linear(configs.seq_len, configs.pred_len)

    def _multi_level_inputs(self, x_enc):
        down_pool = nn.AvgPool1d(self.configs.down_sampling_window)
        x = x_enc.permute(0, 2, 1)
        out = [x_enc]
        for _ in range(self.configs.down_sampling_layers):
            x = down_pool(x)
            out.append(x.permute(0, 2, 1))
        return out

    def forecast(self, x_enc):
        x_list = []
        for i, x in enumerate(self._multi_level_inputs(x_enc)):
            B, T, N = x.size()
            x = self.normalize_layers[i](x, 'norm')
            x_list.append(x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1))
        enc_out_list = [self.enc_embedding(x, None) for x in x_list]
        for i in range(self.layer):
            enc_out_list = self.add_blocks[i](self.res_blocks[i](enc_out_list))
        dec_out = self.predict_layer(enc_out_list[0].permute(0, 2, 1)).permute(0, 2, 1)
        dec_out = self.projection_layer(dec_out).reshape(B, self.configs.c_out, self.pred_len).permute(0, 2, 1).contiguous()
        return self.normalize_layers[0](dec_out, 'denorm')

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in ('long_term_forecast', 'short_term_forecast'):
            return self.forecast(x_enc)
        raise NotImplementedError('TimeKAN only supports forecasting')
