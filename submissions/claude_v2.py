import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Design summary
# - Five small decoders: three recurrent, two low-rank temporal-basis MLPs.
#   Four decode from spikes alone. Only one sees the Ridge trace, as a perturbed
#   and sometimes missing input with no direct skip to the output, because the
#   Ridge features are in-sample on training frames and degrade on later days.
# - Simulated drift is drawn per window and per member. Channels either fall
#   silent or are replaced by the same channel from an unrelated window, which
#   keeps realistic statistics but removes the tuning information. Severity
#   varies between windows, from nearly clean to strongly corrupted.
# - Members are mixed with random convex weights in training, so each one must be
#   a usable decoder by itself. Evaluation uses the plain mean.
# - A multiplicative gate separates stillness from large movements.

N_CH = 96
N_STEPS = 16  # 32 bins of 20 ms pooled into 16 steps of 40 ms


def soft_limit(v, limit):
    """Near-identity for small values, smoothly saturating at +/- limit."""
    return v / torch.sqrt(1.0 + (v / limit) ** 2)


class SpikeDrift(nn.Module):
    """Channel perturbations held constant over a window; identity in eval."""

    def __init__(self, low=0.05, high=0.45, swap_share=0.4, gain=0.25, offset=0.15):
        super().__init__()
        self.low = low
        self.high = high
        self.swap_share = swap_share
        self.gain = gain
        self.offset = offset

    def forward(self, z):  # [B, T, C]
        if not self.training:
            return z
        b, t, c = z.shape
        dev = z.device
        ref = z[:, :1, :]

        # Corruption probability differs between windows.
        p = self.low + (self.high - self.low) * torch.rand(b, 1, 1, device=dev)
        r = torch.rand(b, 1, c, device=dev)
        swapped = r < p * self.swap_share
        silent = (r < p) & ~swapped

        # Every replaced channel has its own donor window, so the replacements
        # do not form a coherent competing movement.
        donor = torch.randint(0, b, (b, 1, c), device=dev).expand(b, t, c)
        z = torch.where(swapped, z.gather(0, donor), z)

        gain = torch.exp(self.gain * torch.randn_like(ref))
        offset = self.offset * torch.randn_like(ref)
        z = (z * gain + offset).masked_fill(silent, 0.0)
        # Keep the expected informative signal equal to that of a clean window.
        return z / (1.0 - p)


class RidgeDrift(nn.Module):
    """Makes the Ridge trace unreliable in training, as it is on later days."""

    def __init__(self, drop=0.3, gain=0.3, offset=0.2):
        super().__init__()
        self.drop = drop
        self.gain = gain
        self.offset = offset

    def forward(self, r):  # [B, T, 2]
        if not self.training:
            return r
        ref = r[:, :1, :]
        gain = torch.exp(self.gain * torch.randn_like(ref))
        offset = self.offset * torch.randn_like(ref)
        keep = (torch.rand(r.shape[0], 1, 1, device=r.device) >= self.drop).to(r.dtype)
        return (r * gain + offset) * keep


class SpikeEncoder(nn.Module):
    """Low-rank spatial projection plus the population mean.

    The population mean weights all channels equally, so it depends little on
    the tuning of any one electrode and offers a stable movement cue.
    """

    def __init__(self, proj):
        super().__init__()
        self.drift = SpikeDrift()
        self.proj = nn.Linear(N_CH, proj)
        self.drop = nn.Dropout(0.1)

    def forward(self, z):
        z = self.drift(z)
        population = 5.0 * z.mean(dim=-1, keepdim=True)
        return torch.cat([self.drop(self.proj(z)), population], dim=-1)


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
    def __init__(self, use_ridge, proj=28, hidden=44):
        super().__init__()
        self.use_ridge = use_ridge
        self.encoder = SpikeEncoder(proj)
        self.ridge_drift = RidgeDrift()
        self.gru = nn.GRU(proj + 1 + (2 if use_ridge else 0), hidden, batch_first=True)
        self.readout = GatedReadout(hidden, 0.25)
        with torch.no_grad():
            for block in self.gru.weight_hh_l0.chunk(3, dim=0):
                nn.init.orthogonal_(block)

    def forward(self, z, ridge_trace):
        u = self.encoder(z)
        if self.use_ridge:
            u = torch.cat([u, self.ridge_drift(ridge_trace)], dim=-1)
        states, _ = self.gru(u)
        return self.readout(states[:, -1])


class BasisMember(nn.Module):
    """Learned temporal basis followed by one hidden layer, spikes only."""

    def __init__(self, spans, proj=22, hidden=52):
        super().__init__()
        self.encoder = SpikeEncoder(proj)
        # Start from boxes over lag ranges, with lag 0 being the current step.
        basis = torch.zeros(N_STEPS, len(spans))
        for k, (near, far) in enumerate(spans):
            basis[N_STEPS - far:N_STEPS - near, k] = 1.0 / math.sqrt(far - near)
        self.basis = nn.Parameter(basis)
        self.hidden = nn.Linear((proj + 1) * len(spans), hidden)
        self.readout = GatedReadout(hidden, 0.25)

    def forward(self, z, ridge_trace):
        u = self.encoder(z)
        feat = torch.matmul(u.transpose(1, 2), self.basis).flatten(1)
        return self.readout(F.silu(self.hidden(feat)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # About 58k trainable parameters in total.
        self.members = nn.ModuleList([
            RecurrentMember(use_ridge=False),
            RecurrentMember(use_ridge=False),
            RecurrentMember(use_ridge=True),
            # Fine recent detail with coarse history.
            BasisMember([(0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 16)]),
            # More even coverage of the window.
            BasisMember([(0, 1), (1, 3), (3, 5), (5, 8), (8, 12), (12, 16)]),
        ])

    def forward(self, x):
        # Pooling pairs of bins keeps the current bin in the last step.
        pooled = F.avg_pool1d(x, kernel_size=2, stride=2).transpose(1, 2)
        # Rare spikes on quiet channels have very large z-scores; limit them.
        z = soft_limit(pooled[:, :, :N_CH], 4.0)
        ridge_trace = soft_limit(pooled[:, :, N_CH:], 4.0)

        preds = torch.stack([m(z, ridge_trace) for m in self.members], dim=1)

        if self.training:
            # Uniform random point on the simplex for each sample.
            u = torch.rand(preds.shape[0], preds.shape[1], 1, device=preds.device)
            w = -torch.log(u.clamp(1e-6, 1.0 - 1e-6))
            w = (w / w.sum(dim=1, keepdim=True)).to(preds.dtype)
            return (preds * w).sum(dim=1)
        return preds.mean(dim=1)


def loss(pred, target):
    # Squared error matches the R2 objective. Fast frames get a mild, capped
    # extra weight to offset the shrinkage caused by the drift simulation.
    # Idle and slow frames keep unit weight, so false movement still costs.
    excess = (target.detach().abs() - 1.0).clamp(0.0, 3.0)
    weight = 1.0 + 0.25 * excess
    return (weight * (pred - target) ** 2).mean()
