"""Probabilistic forecasting head for any point-forecast model.

  --model Prob --prob_model <any model in models/> --prob_head quantile|gaussian|student_t [--quantiles ...]

The wrapped model (built with the same arguments, so e.g. `--prob_model DWT --backbone_model DLinear` works)
gives the point forecast mu [B, P, C]. A small head, shared over channels, reads the instance-normalised input
window and mu and returns the rest of the distribution, scaled by each window's standard deviation:

  quantile   mu is the median; the other levels are mu -/+ cumulative softplus offsets, so quantiles never cross.
             Trained with the pinball loss averaged over levels (default 0.05, 0.10, ..., 0.95).
  gaussian   N(mu, sigma); trained with beta-NLL (beta = 0.5), a stabilised negative log-likelihood.
  student_t  Student-t(nu > 2, mu, sigma); negative log-likelihood. Heavier tails for spiky series.

forward() returns the point forecast (median / mean), so MSE / MAE and every caller work unchanged. The training
loop uses prob_loss() instead of MSE when the model has it, and the test loop asks quantiles() for CRPS, interval
coverage and width (exp/exp_long_term_forecasting.py). This is the "distribution head on a point model" setup of
e.g. ProbTS's point-model baselines, not a native probabilistic architecture (DeepAR, TimeGrad, CSDI).
"""
import copy
import importlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEADS = ('quantile', 'gaussian', 'student_t')
DEFAULT_LEVELS = [round(0.05 * i, 2) for i in range(1, 20)]
EPS = 1e-4
SIGMA_FLOOR = 0.01  # x the window's std
ABS_FLOOR = 0.01    # data units (standardised by TSLib's scaler)
BETA = 0.5          # beta-NLL weight for the Gaussian head


def levels_of(args):
    q = sorted({round(float(x), 4) for x in (getattr(args, 'quantiles', None) or DEFAULT_LEVELS)} | {0.5})
    if q[0] <= 0 or q[-1] >= 1:
        raise ValueError(f'quantiles must be in (0, 1): {q}')
    return q


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.head_kind = getattr(configs, 'prob_head', 'quantile')
        if self.head_kind not in HEADS:
            raise ValueError(f'--prob_head must be one of {HEADS}, got {self.head_kind!r}')
        if getattr(configs, 'use_multi_gpu', False) and getattr(configs, 'use_gpu', False):
            # the distribution of the last forward lives on the module; DataParallel runs forward on replicas
            raise ValueError('--model Prob does not support --use_multi_gpu (DataParallel); use several GPUs through '
                             'the GUI scheduler slots or run_matrix.py --gpus instead')
        inner = getattr(configs, 'prob_model', 'DLinear')
        if inner == 'Prob':
            raise ValueError('--prob_model cannot be Prob')
        a = copy.copy(configs)
        a.model = inner
        self.inner = importlib.import_module(f'models.{inner}').Model(a)
        self.seq_len, self.pred_len = configs.seq_len, configs.pred_len
        self.levels = levels_of(configs) if self.head_kind == 'quantile' else DEFAULT_LEVELS
        self.mid = self.levels.index(0.5) if self.head_kind == 'quantile' else None
        k = {'quantile': len(self.levels) - 1, 'gaussian': 1, 'student_t': 2}[self.head_kind]
        h = getattr(configs, 'prob_hidden', 256)
        self.k = k
        self.head = nn.Sequential(nn.Linear(self.seq_len + self.pred_len, h), nn.GELU(),
                                  nn.Dropout(getattr(configs, 'dropout', 0.1)), nn.Linear(h, self.pred_len * k))
        self._dist = None

    # ---------- forward ----------
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        mu = self.inner(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        C = mu.shape[-1]
        x = x_enc if x_enc.shape[-1] == C else x_enc[..., -C:]  # MS / fewer outputs: the last (target) channels
        mean = x.mean(1, keepdim=True).detach()
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
        z = torch.cat([(x - mean) / sd, (mu - mean) / sd], dim=1)              # [B, L+P, C]
        raw = self.head(z.transpose(1, 2)).view(mu.shape[0], C, self.pred_len, self.k).permute(0, 2, 1, 3)
        if self.head_kind == 'quantile':
            n_lo = self.mid
            off = F.softplus(raw) * sd.unsqueeze(-1) + EPS                    # [B, P, C, Q-1]
            lo = mu.unsqueeze(-1) - torch.flip(torch.cumsum(off[..., :n_lo], -1), [-1])
            hi = mu.unsqueeze(-1) + torch.cumsum(off[..., n_lo:], -1)
            self._dist = ('quantile', torch.cat([lo, mu.unsqueeze(-1), hi], -1))  # [B, P, C, Q], increasing
        else:
            # floors: relative to the window's std, plus an absolute one for flat windows (sd ~ 0), where a tiny
            # sigma would make the NLL explode on the next move. TSLib standardises the data, so 0.01 is 1% of a std.
            sigma = (F.softplus(raw[..., 0]) + SIGMA_FLOOR) * sd + ABS_FLOOR
            nu = 2 + F.softplus(raw[..., 1]) if self.head_kind == 'student_t' else None
            self._dist = (self.head_kind, mu, sigma, nu, sd)
        return mu

    @property
    def aux_loss(self):
        """The wrapped model's extra training loss (TimeBase, DUET), which the training loop adds."""
        return getattr(self.inner, 'aux_loss', None)

    # ---------- training ----------
    def prob_loss(self, y, f_dim=0):
        """Loss of the last forward's distribution against y [B, P, C'] (C' = the channels the loop scores)."""
        kind = self._dist[0]
        if kind == 'quantile':
            q = self._dist[1][:, -self.pred_len:, f_dim:]
            lv = torch.tensor(self.levels, device=q.device, dtype=q.dtype)
            d = y.unsqueeze(-1) - q
            return torch.maximum(lv * d, (lv - 1) * d).mean()
        _, mu, sigma, nu, _ = (t[:, :, f_dim:] if torch.is_tensor(t) else t for t in self._dist)
        zs, zm, zy = sigma, mu, y  # data units: TSLib's scaler already standardises every channel
        if kind == 'gaussian':
            # beta-NLL (Seitzer et al., ICLR 2022), beta = 0.5: the plain NLL's gradient on mu is (y - mu) / sigma^2,
            # which blows up the backbone once sigma gets small; weighting by sigma^(2 beta) (no gradient) keeps it bounded
            nll = torch.log(zs) + 0.5 * ((zy - zm) / zs) ** 2 + 0.5 * math.log(2 * math.pi)
            return (nll * zs.detach() ** (2 * BETA)).mean()
        return -torch.distributions.StudentT(nu, zm, zs).log_prob(zy).mean()

    # ---------- evaluation ----------
    @torch.no_grad()
    def quantiles(self, levels=None, f_dim=0, samples=256):
        """Quantiles [B, P, C', Q] of the last forward at `levels` (default: the head's own levels)."""
        levels = levels or self.levels
        kind = self._dist[0]
        if kind == 'quantile':
            q = self._dist[1][:, :, f_dim:]
            if levels == self.levels:
                return q
            idx = [self.levels.index(l) for l in levels]
            return q[..., idx]
        _, mu, sigma, nu, _ = (t[:, :, f_dim:] if torch.is_tensor(t) else t for t in self._dist)
        p = torch.tensor(levels, device=mu.device, dtype=mu.dtype)
        if kind == 'gaussian':
            return mu.unsqueeze(-1) + sigma.unsqueeze(-1) * math.sqrt(2) * torch.erfinv(2 * p - 1)
        # Student-t has no closed-form icdf in torch: sort samples and interpolate (torch.quantile caps the size).
        # Channels go in chunks so samples x batch x horizon x channels stays small (ECL: 321 channels).
        pos = p * (samples - 1)
        lo, frac = pos.floor().long(), (pos - pos.floor()).view(-1, 1, 1, 1)
        hi = torch.clamp(lo + 1, max=samples - 1)
        step = max(1, 8_000_000 // (samples * mu.shape[0] * mu.shape[1]))
        out = []
        for c in range(0, mu.shape[2], step):
            sl = slice(c, c + step)
            draws = torch.sort(torch.distributions.StudentT(nu[:, :, sl], mu[:, :, sl], sigma[:, :, sl]).sample((samples,)),
                               dim=0).values
            out.append(draws[lo] * (1 - frac) + draws[hi] * frac)                               # [Q, B, P, c]
        return torch.cat(out, -1).permute(1, 2, 3, 0)
