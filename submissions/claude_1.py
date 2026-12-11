# Design: gated residual decoder on top of the supplied causal Ridge prediction.
#   * Two different small branches (a GRU over 40 ms bins, and a low-rank
#     multi-lag MLP) each produce a full prediction. Their average acts as a
#     small ensemble. Random per-sample mixing in training keeps each branch
#     useful on its own.
#   * Each branch outputs gate * (scale * ridge + correction). The gate lies in
#     (0, 2), so it can suppress output during stillness and expand peaks.
#   * Day drift is simulated in training mode only: lost channels, channels
#     carrying unrelated activity, gain changes, baseline offsets, noise, and
#     an imperfect Ridge input.
#   * The loss is squared error (aligned with R2) with mild, bounded extra
#     weight on fast frames.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


N_CH = 96
N_OUT = 2
N_BINS = 32


class DriftAugment(nn.Module):
    """Per-window simulation of cross-day recording changes (training only)."""

    def __init__(self, p_drop=0.20, p_swap=0.05, gain_sd=0.20,
                 offset_sd=0.12, noise_sd=0.20,
                 ridge_gain_sd=0.15, ridge_offset_sd=0.08):
        super().__init__()
        self.p_drop = p_drop
        self.p_swap = p_swap
        self.gain_sd = gain_sd
        self.offset_sd = offset_sd
        self.noise_sd = noise_sd
        self.ridge_gain_sd = ridge_gain_sd
        self.ridge_offset_sd = ridge_offset_sd

    def forward(self, n, r):
        if not self.training:
            return n, r
        b, c, _ = n.shape
        ref = n[:, :, :1]

        # Some channels carry another window's activity: plausible spiking
        # statistics, but no relation to the current movement.
        perm = torch.randperm(b, device=n.device)
        swap = torch.rand_like(ref) < self.p_swap
        n = torch.where(swap, n[perm], n)

        # Slow changes are constant within a window; noise is per bin.
        gain = torch.exp(self.gain_sd * torch.randn_like(ref))
        offset = self.offset_sd * torch.randn_like(ref)
        n = n * gain + offset + self.noise_sd * torch.randn_like(n)

        # Whole-channel dropout discourages reliance on individual units.
        keep = (torch.rand_like(ref) >= self.p_drop).to(n.dtype)
        n = n * keep / (1.0 - self.p_drop)

        # Ridge was fitted on the training frames, so it looks more reliable
        # there than it will on a new day.
        r_ref = r[:, :, :1]
        r = r * (1.0 + self.ridge_gain_sd * torch.randn_like(r_ref))
        r = r + self.ridge_offset_sd * torch.randn_like(r_ref)
        return n, r


class GatedHead(nn.Module):
    """Returns gate * (scale * ridge + correction); starts exactly at Ridge."""

    def __init__(self, d_in):
        super().__init__()
        self.proj = nn.Linear(d_in, 2 * N_OUT)
        self.ridge_scale = nn.Parameter(torch.ones(N_OUT))
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h, ridge_now):
        delta, g = self.proj(h).chunk(2, dim=-1)
        gate = 2.0 * torch.sigmoid(g)
        return gate * (self.ridge_scale * ridge_now + delta)


class RecurrentBranch(nn.Module):
    """Low-rank spatial projection, 40 ms pooling, then a compact GRU."""

    def __init__(self, d_spatial=32, d_hidden=64, p=0.3):
        super().__init__()
        self.spatial = nn.Conv1d(N_CH, d_spatial, 1)
        nn.init.normal_(self.spatial.weight, std=1.0 / math.sqrt(N_CH))
        nn.init.zeros_(self.spatial.bias)
        self.in_drop = nn.Dropout(0.1)
        self.gru = nn.GRU(d_spatial + N_OUT, d_hidden, batch_first=True)
        self.out_drop = nn.Dropout(p)
        self.head = GatedHead(d_hidden)

    def forward(self, n, r):
        # 32 bins divide evenly by two, so the last step ends at the current bin.
        # The sqrt(2) factor restores the scale of averaged independent noise.
        z = F.avg_pool1d(self.spatial(n), 2) * math.sqrt(2.0)
        z = self.in_drop(F.softsign(z / 3.0) * 3.0)
        q = F.avg_pool1d(r, 2)
        seq = torch.cat([z, q], dim=1).transpose(1, 2)
        out, _ = self.gru(seq)
        return self.head(self.out_drop(out[:, -1]), r[:, :, -1])


class LagBranch(nn.Module):
    """Learned shared temporal filters with a low-rank map for each filter."""

    def __init__(self, rank=16, d_hidden=64, p=0.3):
        super().__init__()
        # Five consecutive 80 ms boxes plus one long context filter, all with
        # unit L2 norm. They remain trainable.
        k = 6
        basis = torch.zeros(k, N_BINS)
        for i in range(k - 1):
            end = N_BINS - 4 * i
            basis[i, end - 4:end] = 0.5
        basis[k - 1, :] = 1.0 / math.sqrt(N_BINS)
        self.basis = nn.Parameter(basis)

        self.spatial = nn.Parameter(
            torch.randn(k, N_CH, rank) / math.sqrt(N_CH))
        self.pre_drop = nn.Dropout(0.15)
        self.fc = nn.Linear(k * rank + 2 * N_OUT, d_hidden)
        self.out_drop = nn.Dropout(p)
        self.head = GatedHead(d_hidden)

    def forward(self, n, r):
        f = torch.matmul(n, self.basis.t())              # [B, C, K]
        f = f.permute(2, 0, 1)                           # [K, B, C]
        z = torch.bmm(f, self.spatial)                   # [K, B, rank]
        z = self.pre_drop(z.permute(1, 0, 2).flatten(1))
        now = r[:, :, -1]
        trend = now - r[:, :, -9:-1].mean(dim=-1)
        h = F.silu(self.fc(torch.cat([z, now, trend], dim=1)))
        return self.head(self.out_drop(h), now)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.augment = DriftAugment()
        self.recurrent = RecurrentBranch()
        self.lagged = LagBranch()

    def forward(self, x):
        n = x[:, :N_CH]
        r = x[:, N_CH:N_CH + N_OUT]

        # Near-linear for ordinary values; limits rare spikes on almost silent
        # channels, whose normalized values can be very large.
        n = 5.0 * torch.tanh(n / 5.0)
        n, r = self.augment(n, r)

        a = self.recurrent(n, r)
        b = self.lagged(n, r)
        if self.training:
            w = torch.rand_like(a[:, :1])
            return w * a + (1.0 - w) * b
        return 0.5 * (a + b)


def loss(pred, target):
    # Squared error follows the variance-weighted R2 objective. The additional
    # weight is zero below 0.5 SD and saturates at +0.75, which counters peak
    # underestimation without letting rare extremes dominate an update.
    speed = target.abs()
    weight = 1.0 + 0.25 * (speed - 0.5).clamp(min=0.0, max=3.0)
    return (weight * (pred - target).square()).mean()
