import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Revised design for long-horizon drift.
# - Five small decoders (three recurrent, two temporal-basis MLPs), averaged at
#   evaluation and randomly convex-mixed in training so each is usable alone.
# - Drift simulation per window: channels go silent, are replaced by unrelated
#   activity, or swap tuning with another channel of the same window; plus
#   per-channel and global gain changes. Members use different severities so
#   the ensemble covers both near-clean and heavily drifted days.
# - Dead-channel compensation that also works at test time: a channel that is
#   exactly zero over the whole window (rolling stats of a silent electrode)
#   is treated as missing, and the spatial projection is rescaled by the share
#   of live channels, so lost electrodes do not simply shrink the output.
# - Ridge trace enters only one member, perturbed, often dropped, saturated
#   early and without an output skip, so fast peaks come from spikes.

N_CH = 96
N_STEPS = 16


def soft_limit(v, limit):
    return v / torch.sqrt(1.0 + (v / limit) ** 2)


class Drift(nn.Module):
    def __init__(self, low, high, foreign=0.25, shuffle=0.25, gain=0.3, glob=0.15):
        super().__init__()
        self.low, self.high = low, high
        self.foreign, self.shuffle = foreign, shuffle
        self.gain, self.glob = gain, glob

    def forward(self, z):  # [B, T, C]
        if not self.training:
            return z
        b, t, c = z.shape
        dev = z.device
        p = self.low + (self.high - self.low) * torch.rand(b, 1, 1, device=dev)
        r = torch.rand(b, 1, c, device=dev)
        a = p * self.foreign
        s = p * (self.foreign + self.shuffle)
        foreign = r < a
        shuffled = (r >= a) & (r < s)
        silent = (r >= s) & (r < p)
        donor = torch.randint(0, b, (b, 1, c), device=dev).expand(b, t, c)
        other = torch.randint(0, c, (b, 1, c), device=dev).expand(b, t, c)
        zf = z.gather(0, donor)
        zs = z.gather(2, other)
        z = torch.where(foreign, zf, torch.where(shuffled, zs, z))
        g = self.gain * torch.randn(b, 1, c, device=dev) + self.glob * torch.randn(b, 1, 1, device=dev)
        return (z * torch.exp(g)).masked_fill(silent, 0.0)


class RidgeDrift(nn.Module):
    def __init__(self, drop=0.4, gain=0.35, offset=0.2):
        super().__init__()
        self.drop, self.gain, self.offset = drop, gain, offset

    def forward(self, r):
        if not self.training:
            return r
        b = r.shape[0]
        dev = r.device
        g = torch.exp(self.gain * torch.randn(b, 1, 2, device=dev))
        o = self.offset * torch.randn(b, 1, 2, device=dev)
        keep = (torch.rand(b, 1, 1, device=dev) >= self.drop).to(r.dtype)
        return (r * g + o) * keep


class Encoder(nn.Module):
    """Live-channel-normalized low-rank projection plus population mean and RMS."""

    def __init__(self, proj, low, high):
        super().__init__()
        self.drift = Drift(low, high)
        self.proj = nn.Linear(N_CH, proj)
        self.drop = nn.Dropout(0.1)

    def forward(self, z):
        z = self.drift(z)
        alive = (z.abs().amax(dim=1, keepdim=True) > 1e-6).to(z.dtype)
        n = alive.sum(dim=-1, keepdim=True).clamp_min(12.0)
        u = F.linear(z, self.proj.weight) * (N_CH / n) + self.proj.bias
        mean = 5.0 * z.sum(dim=-1, keepdim=True) / n
        rms = torch.sqrt((z * z).sum(dim=-1, keepdim=True) / n + 1e-4)
        return torch.cat([self.drop(u), mean, rms], dim=-1)


class GatedReadout(nn.Module):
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
    def __init__(self, use_ridge, low, high, proj=24, hidden=44):
        super().__init__()
        self.use_ridge = use_ridge
        self.encoder = Encoder(proj, low, high)
        self.ridge_drift = RidgeDrift()
        self.gru = nn.GRU(proj + 2 + (2 if use_ridge else 0), hidden, batch_first=True)
        self.readout = GatedReadout(hidden, 0.25)
        with torch.no_grad():
            for block in self.gru.weight_hh_l0.chunk(3, dim=0):
                nn.init.orthogonal_(block)

    def forward(self, z, ridge):
        u = self.encoder(z)
        if self.use_ridge:
            u = torch.cat([u, self.ridge_drift(ridge)], dim=-1)
        states, _ = self.gru(u)
        return self.readout(states[:, -1])


class BasisMember(nn.Module):
    def __init__(self, spans, low, high, proj=20, hidden=48):
        super().__init__()
        self.encoder = Encoder(proj, low, high)
        basis = torch.zeros(N_STEPS, len(spans))
        for k, (near, far) in enumerate(spans):
            basis[N_STEPS - far:N_STEPS - near, k] = 1.0 / math.sqrt(far - near)
        self.basis = nn.Parameter(basis)
        self.hidden = nn.Linear((proj + 2) * len(spans), hidden)
        self.readout = GatedReadout(hidden, 0.25)

    def forward(self, z, ridge):
        u = self.encoder(z)
        feat = torch.matmul(u.transpose(1, 2), self.basis).flatten(1)
        return self.readout(F.silu(self.hidden(feat)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # About 53.5k trainable parameters.
        self.members = nn.ModuleList([
            RecurrentMember(False, 0.0, 0.35),
            RecurrentMember(False, 0.1, 0.6),
            RecurrentMember(True, 0.05, 0.5),
            BasisMember([(0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 16)], 0.05, 0.5),
            BasisMember([(0, 1), (1, 3), (3, 5), (5, 8), (8, 12), (12, 16)], 0.1, 0.6),
        ])

    def forward(self, x):
        pooled = F.avg_pool1d(x, kernel_size=2, stride=2).transpose(1, 2)
        z = soft_limit(pooled[:, :, :N_CH], 4.0)
        ridge = soft_limit(pooled[:, :, N_CH:], 2.0)
        preds = torch.stack([m(z, ridge) for m in self.members], dim=1)
        if self.training:
            u = torch.rand(preds.shape[0], preds.shape[1], 1, device=preds.device)
            w = -torch.log(u.clamp(1e-6, 1.0 - 1e-6))
            w = (w / w.sum(dim=1, keepdim=True)).to(preds.dtype)
            return (preds * w).sum(dim=1)
        return preds.mean(dim=1)


def loss(pred, target):
    # MSE matches R2; fast frames get a capped extra weight against shrinkage.
    excess = (target.detach().abs() - 1.0).clamp(0.0, 3.0)
    weight = 1.0 + 0.3 * excess
    return (weight * (pred - target) ** 2).mean()
