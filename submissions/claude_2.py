import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Design summary
# - Four small, diverse decoders (2 recurrent, 2 low-rank temporal-basis MLPs).
#   Within each pair, one corrects the Ridge prediction and the other decodes
#   from spikes alone, so the average does not rely fully on either source.
# - Each decoder sees its own simulated drift in training: whole-channel dropout,
#   per-channel gain jitter and baseline offsets held constant over the window.
# - In training, members are mixed with random convex weights per sample. The
#   loss therefore trains every member to be a usable decoder on its own, and
#   evaluation uses the plain mean.
# - A multiplicative readout gate helps represent stillness versus large peaks.

N_CH = 96
N_STEPS = 16  # 32 bins of 20 ms pooled into 16 steps of 40 ms


class DriftAugment(nn.Module):
    """Per-window channel perturbations that imitate day-to-day changes."""

    def __init__(self, drop=0.2, gain=0.2, offset=0.12):
        super().__init__()
        self.drop = drop
        self.gain = gain
        self.offset = offset

    def forward(self, z):  # [B, T, C]
        if not self.training:
            return z
        b, _, c = z.shape
        ref = z[:, :1, :]
        gain = torch.exp(self.gain * torch.randn_like(ref))
        offset = self.offset * torch.randn_like(ref)
        keep = (torch.rand(b, 1, c, device=z.device) >= self.drop).to(z.dtype)
        return (z * gain + offset) * keep / (1.0 - self.drop)


class GatedReadout(nn.Module):
    """Linear velocity times a state-dependent gain in (0, 2), initially near 1."""

    def __init__(self, dim, drop):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.velocity = nn.Linear(dim, 2)
        self.gate = nn.Linear(dim, 2)
        with torch.no_grad():
            self.velocity.weight.mul_(0.5)
            self.velocity.bias.zero_()
            self.gate.weight.mul_(0.1)
            self.gate.bias.zero_()

    def forward(self, h):
        h = self.drop(h)
        return self.velocity(h) * (2.0 * torch.sigmoid(self.gate(h)))


class RecurrentMember(nn.Module):
    def __init__(self, use_ridge, proj=32, hidden=48):
        super().__init__()
        self.use_ridge = use_ridge
        self.augment = DriftAugment()
        self.proj = nn.Linear(N_CH, proj)
        self.in_drop = nn.Dropout(0.1)
        self.gru = nn.GRU(proj + (2 if use_ridge else 0), hidden, batch_first=True)
        self.readout = GatedReadout(hidden, 0.25)
        if use_ridge:
            self.ridge_gain = nn.Parameter(torch.full((2,), 0.7))
        with torch.no_grad():
            for block in self.gru.weight_hh_l0.chunk(3, dim=0):
                nn.init.orthogonal_(block)

    def forward(self, z, ridge_trace, ridge_now):
        u = self.in_drop(self.proj(self.augment(z)))
        if self.use_ridge:
            u = torch.cat([u, ridge_trace], dim=-1)
        states, _ = self.gru(u)
        out = self.readout(states[:, -1])
        if self.use_ridge:
            out = out + self.ridge_gain * ridge_now
        return out


class BasisMember(nn.Module):
    """Low-rank spatial projection, learned temporal basis, one hidden layer."""

    def __init__(self, use_ridge, proj=24, hidden=64):
        super().__init__()
        self.use_ridge = use_ridge
        self.augment = DriftAugment()
        self.proj = nn.Linear(N_CH, proj)
        # Start from boxes that widen with lag: fine detail now, coarse history.
        spans = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 16)]
        basis = torch.zeros(N_STEPS, len(spans))
        for k, (near, far) in enumerate(spans):
            basis[N_STEPS - far:N_STEPS - near, k] = 1.0 / math.sqrt(far - near)
        self.basis = nn.Parameter(basis)
        n_feat = (proj + (2 if use_ridge else 0)) * len(spans)
        self.in_drop = nn.Dropout(0.1)
        self.hidden = nn.Linear(n_feat, hidden)
        self.readout = GatedReadout(hidden, 0.25)
        if use_ridge:
            self.ridge_gain = nn.Parameter(torch.full((2,), 0.7))

    def forward(self, z, ridge_trace, ridge_now):
        u = self.proj(self.augment(z))
        if self.use_ridge:
            u = torch.cat([u, ridge_trace], dim=-1)
        feat = torch.matmul(u.transpose(1, 2), self.basis).flatten(1)
        h = F.silu(self.hidden(self.in_drop(feat)))
        out = self.readout(h)
        if self.use_ridge:
            out = out + self.ridge_gain * ridge_now
        return out


def soft_limit(v, limit):
    """Near-identity for small values, smoothly saturating at +/- limit."""
    return v / torch.sqrt(1.0 + (v / limit) ** 2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # About 55k trainable parameters in total.
        self.members = nn.ModuleList([
            RecurrentMember(use_ridge=True),
            RecurrentMember(use_ridge=False),
            BasisMember(use_ridge=True),
            BasisMember(use_ridge=False),
        ])

    def forward(self, x):
        # Pooling pairs of bins keeps the current bin in the last step.
        pooled = F.avg_pool1d(x, kernel_size=2, stride=2).transpose(1, 2)
        # Rare spikes on quiet channels have very large z-scores; limit them.
        z = soft_limit(pooled[:, :, :N_CH], 4.0)
        ridge_trace = soft_limit(pooled[:, :, N_CH:], 4.0)
        ridge_now = x[:, N_CH:, -1]

        preds = torch.stack(
            [m(z, ridge_trace, ridge_now) for m in self.members], dim=1
        )  # [B, M, 2]

        if self.training:
            # Uniform random point on the simplex for each sample.
            u = torch.rand(preds.shape[0], preds.shape[1], 1, device=preds.device)
            w = -torch.log(u.clamp(1e-6, 1.0 - 1e-6))
            w = (w / w.sum(dim=1, keepdim=True)).to(preds.dtype)
            return (preds * w).sum(dim=1)
        return preds.mean(dim=1)


def loss(pred, target):
    # Squared error matches the R2 objective. Fast frames get a mild, capped
    # extra weight to counter peak underestimation without inflating
    # predictions too much on drifted days.
    excess = (target.detach().abs() - 1.0).clamp(0.0, 3.0)
    weight = 1.0 + 0.2 * excess
    return (weight * (pred - target) ** 2).mean()
