"""Layers of DUET, from the authors' code https://github.com/decisionintelligence/DUET (MIT), commit dcc6e67
(ts_benchmark/baselines/duet). RevIN and series_decomp are TSLib's, which are the same.

Temporal clustering: a sparsely gated mixture of DLinear-style experts (noisy top-k gating, as in
Shazeer et al. 2017) with a load-balancing loss. Channel clustering: a learnable Mahalanobis distance
between amplitude spectra gives channel-pair probabilities, sampled into an attention mask (Gumbel).
"""
import math
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.distributions.normal import Normal

from layers.Autoformer_EncDec import series_decomp
from layers.StandardNorm import Normalize


class LinearExtractor(nn.Module):
    """DLinear without the individual option, mapping seq_len to d_model; weights start at 1 / seq_len."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len, self.out_len = configs.seq_len, configs.d_model
        self.decompsition = series_decomp(configs.moving_avg)
        self.enc_in = 1 if configs.CI else configs.enc_in
        self.Linear_Seasonal = nn.Linear(self.seq_len, self.out_len)
        self.Linear_Trend = nn.Linear(self.seq_len, self.out_len)
        self.Linear_Seasonal.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.out_len, self.seq_len]))
        self.Linear_Trend.weight = nn.Parameter((1 / self.seq_len) * torch.ones([self.out_len, self.seq_len]))

    def forward(self, x):
        if x.shape[0] == 0:
            return torch.empty((0, self.out_len, self.enc_in), device=x.device)
        seasonal, trend = self.decompsition(x)
        out = self.Linear_Seasonal(seasonal.permute(0, 2, 1)) + self.Linear_Trend(trend.permute(0, 2, 1))
        return out.permute(0, 2, 1)


class RouterEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.distribution_fit = nn.Sequential(
            nn.Linear(config.seq_len, config.hidden_size, bias=False), nn.ReLU(),
            nn.Linear(config.hidden_size, config.num_experts, bias=False))

    def forward(self, x):
        return self.distribution_fit(torch.mean(x, dim=-1))


class SparseDispatcher:
    """Send each sample to the experts whose gate is non-zero and add their outputs back, weighted by the gates."""

    def __init__(self, num_experts, gates):
        self._gates = gates
        sorted_experts, index_sorted_experts = torch.nonzero(gates).sort(0)
        _, self._expert_index = sorted_experts.split(1, dim=1)
        self._batch_index = torch.nonzero(gates)[index_sorted_experts[:, 1], 0]
        self._part_sizes = (gates > 0).sum(0).tolist()
        gates_exp = gates[self._batch_index.flatten()]
        self._nonzero_gates = torch.gather(gates_exp, 1, self._expert_index)

    def dispatch(self, inp):
        return torch.split(inp[self._batch_index].squeeze(1), self._part_sizes, dim=0)

    def combine(self, expert_out):
        stitched = torch.einsum("i...,ij->i...", torch.cat(expert_out, 0), self._nonzero_gates)
        shape = list(expert_out[-1].shape)
        shape[0] = self._gates.size(0)
        zeros = torch.zeros(*shape, requires_grad=True, device=stitched.device)
        return zeros.index_add(0, self._batch_index, stitched.float())


class LinearExtractorCluster(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.noisy_gating = config.noisy_gating
        self.num_experts = config.num_experts
        self.k = config.duet_k
        assert self.k <= self.num_experts
        self.experts = nn.ModuleList([LinearExtractor(config) for _ in range(self.num_experts)])
        self.W_h = nn.Parameter(torch.eye(self.num_experts))
        self.gate = RouterEncoder(config)
        self.noise = RouterEncoder(config)
        self.n_vars = config.enc_in
        self.revin = Normalize(self.n_vars, affine=True)
        self.CI = config.CI
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

    @staticmethod
    def cv_squared(x):
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + 1e-10)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)
        top_values_flat = noisy_top_values.flatten()
        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.k
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)
        is_in = torch.gt(noisy_values, threshold_if_in)
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in - 1), 1)
        normal = Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)
        return torch.where(is_in, prob_if_in, prob_if_out)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        clean_logits = self.gate(x)
        if self.noisy_gating and train:
            noise_stddev = self.softplus(self.noise(x)) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits @ self.W_h
        else:
            logits = clean_logits
        logits = self.softmax(logits)
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits, top_k_indices = top_logits[:, :self.k], top_indices[:, :self.k]
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)
        zeros = torch.zeros_like(logits, requires_grad=True)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)
        if self.noisy_gating and self.k < self.num_experts and train:
            load = self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits).sum(0)
        else:
            load = (gates > 0).sum(0)
        return gates, load

    def forward(self, x):
        gates, load = self.noisy_top_k_gating(x, self.training)
        loss = self.cv_squared(gates.sum(0)) + self.cv_squared(load)
        dispatcher = SparseDispatcher(self.num_experts, gates)
        if self.CI:
            x_norm = rearrange(x, "(x y) l c -> x l (y c)", y=self.n_vars)
            x_norm = self.revin(x_norm, "norm")
            x_norm = rearrange(x_norm, "x l (y c) -> (x y) l c", y=self.n_vars)
        else:
            x_norm = self.revin(x, "norm")
        expert_inputs = dispatcher.dispatch(x_norm)
        expert_outputs = [self.experts[i](expert_inputs[i]) for i in range(self.num_experts)]
        return dispatcher.combine(expert_outputs), loss


class MaskedFullAttention(nn.Module):
    """Full attention where the 0/1 mask multiplies the scores and masked pairs get -log(1e10)."""

    def __init__(self, mask_flag=True, scale=None, attention_dropout=0.1):
        super().__init__()
        self.scale, self.mask_flag = scale, mask_flag
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, H, E = queries.shape
        scale = self.scale or 1.0 / sqrt(E)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            scores = scores * attn_mask + torch.where(attn_mask == 0, -math.log(1e10), 0)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,bshd->blhd", A, values).contiguous(), None


class MahalanobisMask(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        frequency_size = input_size // 2 + 1
        self.A = nn.Parameter(torch.randn(frequency_size, frequency_size), requires_grad=True)

    def calculate_prob_distance(self, X):
        XF = torch.abs(torch.fft.rfft(X, dim=-1))
        diff = XF.unsqueeze(2) - XF.unsqueeze(1)  # B x C x C x D
        temp = torch.einsum("dk,bxck->bxcd", self.A, diff)
        exp_dist = 1 / (torch.einsum("bxcd,bxcd->bxc", temp, temp) + 1e-10)
        C = exp_dist.shape[-1]
        off_diag = (1 - torch.eye(C, device=X.device)).expand(exp_dist.shape[0], C, C)
        exp_dist = exp_dist * off_diag
        exp_max, _ = torch.max(exp_dist, dim=-1, keepdim=True)
        p = exp_dist / exp_max.detach()
        p = (p * off_diag + torch.eye(C, device=X.device)) * 0.99
        return p

    @staticmethod
    def bernoulli_gumbel_rsample(distribution_matrix):
        b, c, d = distribution_matrix.shape
        flat = rearrange(distribution_matrix, "b c d -> (b c d) 1")
        r_flat = 1 - flat
        logits = torch.concat([torch.log(flat / r_flat), torch.log(r_flat / flat)], dim=-1)
        sample = F.gumbel_softmax(logits, hard=True)
        return rearrange(sample[..., 0], "(b c d) -> b c d", b=b, c=c, d=d)

    def forward(self, X):
        return self.bernoulli_gumbel_rsample(self.calculate_prob_distance(X)).unsqueeze(1)
