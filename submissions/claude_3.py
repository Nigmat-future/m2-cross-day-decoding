import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Design summary
# --------------
# * The causal Ridge prediction is the starting point. Each expert emits a
#   bounded multiplicative gain (suppress jitter at rest, expand peaks) and an
#   additive correction, so the network begins at the Ridge solution.
# * Three small, structurally different experts (fine GRU, coarse GRU, low-rank
#   lag MLP) are averaged at inference to reduce variance on unseen days.
# * In training each sample uses random convex expert weights, so every expert
#   must be useful alone rather than only as part of a co-adapted sum.
# * Day drift is imitated by per-channel dropout, gain jitter and offset jitter,
#   constant within a window and drawn independently for each expert.

N_CH = 96
N_BINS = 32


def _compress(x, scale):
    # Near-linear for small values, logarithmic for rare-spike outliers.
    return scale * torch.asinh(x / scale)


class DriftAugment(nn.Module):
    """Training-only simulation of lost units, gain changes and baseline drift."""

    def __init__(self, p_drop=0.25, gain_sd=0.20, offset_sd=0.12):
        super().__init__()
        self.p_drop = p_drop
        self.gain_sd = gain_sd
        self.offset_sd = offset_sd

    def forward(self, x):
        if not self.training:
            return x
        b, c, _ = x.shape
        ref = x[:, :, :1]
        gain = 1.0 + self.gain_sd * torch.randn_like(ref)
        offset = self.offset_sd * torch.randn_like(ref)
        # The dropout rate varies by sample: some windows lose few channels,
        # others lose many, as happens between recording days.
        rate = 2.0 * self.p_drop * torch.rand(
            b, 1, 1, device=x.device, dtype=x.dtype
        )
        keep = (torch.rand_like(ref) >= rate).to(x.dtype)
        return (x * gain + offset) * keep / (1.0 - rate)


def _make_spatial(rank):
    layer = nn.Linear(N_CH, rank, bias=False)
    nn.init.normal_(layer.weight, std=1.0 / math.sqrt(N_CH))
    return layer


def _make_head(width):
    # Two additive corrections followed by two gain logits.
    layer = nn.Linear(width, 4)
    nn.init.normal_(layer.weight, std=0.01)
    nn.init.zeros_(layer.bias)
    return layer


class RecurrentExpert(nn.Module):
    """Spatial projection, learned causal pooling, then a short GRU."""

    def __init__(self, rank, hidden, kernel, stride):
        super().__init__()
        self.kernel = kernel
        self.stride = stride
        self.augment = DriftAugment()
        self.spatial = _make_spatial(rank)
        self.pool = nn.Conv1d(
            rank, rank, kernel, stride=stride, groups=rank, bias=True
        )
        # Start as a noise-normalized boxcar, a sensible rate estimator.
        nn.init.constant_(self.pool.weight, 1.0 / math.sqrt(kernel))
        nn.init.zeros_(self.pool.bias)
        self.latent_drop = nn.Dropout(0.15)
        self.gru = nn.GRU(rank + 2, hidden, batch_first=True)
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                for block in p.chunk(3, dim=0):
                    nn.init.orthogonal_(block)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)
        self.out_drop = nn.Dropout(0.30)
        self.head = _make_head(hidden)

    def forward(self, spikes, ridge):
        z = self.spatial(self.augment(spikes).transpose(1, 2)).transpose(1, 2)
        # Kernel and stride are chosen so the last patch ends at the current bin.
        z = self.pool(z)
        r = F.avg_pool1d(ridge, self.kernel, self.stride)
        seq = torch.cat([self.latent_drop(z), r], dim=1).transpose(1, 2)
        states, _ = self.gru(seq.contiguous())
        return self.head(self.out_drop(states[:, -1]))


class LagExpert(nn.Module):
    """Low-rank space-by-lag features followed by a shallow nonlinear readout."""

    def __init__(self, rank, hidden):
        super().__init__()
        self.augment = DriftAugment()
        self.spatial = _make_spatial(rank)
        # Lag ranges counted backward from the current bin.
        ranges = [(0, 2), (2, 6), (6, 10), (10, 16), (16, 24), (24, 32)]
        basis = torch.zeros(N_BINS, len(ranges))
        for k, (a, b) in enumerate(ranges):
            basis[N_BINS - b:N_BINS - a, k] = 1.0 / math.sqrt(b - a)
        self.basis = nn.Parameter(basis)
        n_lag = len(ranges)
        self.in_drop = nn.Dropout(0.20)
        self.hidden = nn.Linear((rank + 2) * n_lag, hidden)
        self.out_drop = nn.Dropout(0.30)
        self.head = _make_head(hidden)

    def forward(self, spikes, ridge):
        # Collapse time first: cheaper, and equivalent since both maps are linear.
        z = torch.matmul(self.augment(spikes), self.basis)
        z = self.spatial(z.transpose(1, 2)).flatten(1)
        r = 0.5 * torch.matmul(ridge, self.basis).flatten(1)
        h = F.silu(self.hidden(torch.cat([self.in_drop(z), r], dim=1)))
        return self.head(self.out_drop(h))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(
            [
                RecurrentExpert(rank=32, hidden=56, kernel=4, stride=2),
                RecurrentExpert(rank=32, hidden=56, kernel=8, stride=4),
                LagExpert(rank=24, hidden=64),
            ]
        )

    def forward(self, x):
        spikes = _compress(x[:, :N_CH], 2.5)
        ridge_raw = x[:, N_CH:N_CH + 2]
        ridge_now = ridge_raw[:, :, -1]

        ridge = _compress(ridge_raw, 2.0)
        if self.training:
            # Ridge was fitted on these same training frames, so its features
            # look more trustworthy here than they will on a new day.
            ref = ridge[:, :, :1]
            ridge = ridge * (1.0 + 0.10 * torch.randn_like(ref))
            ridge = ridge + 0.08 * torch.randn_like(ref)

        preds = []
        for expert in self.experts:
            out = expert(spikes, ridge)
            delta, gain_logit = out[:, :2], out[:, 2:]
            # The gain lies in (0, 2) and starts near one.
            preds.append(ridge_now * (1.0 + torch.tanh(gain_logit)) + delta)
        preds = torch.stack(preds, dim=0)

        if self.training:
            # Uniform random point on the simplex for each sample.
            u = torch.rand(
                preds.shape[0], preds.shape[1], 1,
                device=preds.device, dtype=preds.dtype,
            ).clamp(1e-6, 1.0 - 1e-6)
            w = -torch.log(u)
            w = w / w.sum(dim=0, keepdim=True)
            return (w * preds).sum(dim=0)
        return preds.mean(dim=0)


def loss(pred, target):
    # Squared error stays dominant because it matches R2. A smooth ramp adds
    # modest emphasis on fast frames, and an absolute-error term active only
    # there targets fast-frame MAE without shrinking predictions toward rest.
    err = pred - target
    fast = ((target.abs() - 1.0) / 1.5).clamp(0.0, 1.0)
    squared = (1.0 + 0.30 * fast) * err.square()
    absolute = 0.20 * fast * F.smooth_l1_loss(
        pred, target, reduction="none", beta=0.25
    )
    return (squared + absolute).mean()
