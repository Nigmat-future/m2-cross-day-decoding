import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Round 4 design, evolved from the previous five-member ensemble.
# - Five small decoders: three recurrent, two low-rank temporal-basis MLPs.
#   Four decode from spikes alone. One also sees the Ridge trace, but perturbed,
#   often missing, and with no skip to the output. The Ridge fit is in-sample
#   on training frames and loses most of its accuracy a year later.
# - Drift simulation is stronger and broader than before, because test dates are
#   all at least a year out:
#     * silenced channels, and channels replaced by the same channel from an
#       unrelated window, which removes tuning but keeps realistic statistics;
#     * within-window channel permutation, so a channel's signal reappears on
#       another electrode, the way units migrate across an array over months;
#     * per-channel gain and offset, plus additive noise of window-specific
#       strength.
#   Severity is drawn per window, from nearly clean to heavily corrupted.
# - Two permutation-invariant population cues (mean and RMS across channels)
#   feed every member. They do not depend on electrode identity, so they stay
#   usable for movement-versus-stillness and speed after tuning changes. The
#   multiplicative gate can use them to scale up large movements.
# - Members are mixed with random convex weights in training, so each must be a
#   usable decoder alone. Evaluation uses the plain mean.
# - Loss: squared error, which matches R2, with a mild capped weight on fast
#   frames, plus a small asymmetric term that penalizes only undershoot on fast
#   frames. Slow and idle frames keep unit weight, so the model is not pushed to
#   inflate all outputs.
# About 59.0k trainable parameters.

N_CH = 96
N_STEPS = 16  # 32 bins of 20 ms pooled into 16 steps of 40 ms


def soft_limit(v, limit):
    """Near-identity for small values, smoothly saturating at +/- limit."""
    return v / torch.sqrt(1.0 + (v / limit) ** 2)


class SpikeDrift(nn.Module):
    """Channel perturbations held constant over a window; identity in eval."""

    def __init__(self, low=0.05, high=0.5, swap_share=0.4, perm_max=0.35,
                 gain=0.3, offset=0.15, noise=0.3):
        super().__init__()
        self.low, self.high, self.swap_share = low, high, swap_share
        self.perm_max, self.gain, self.offset, self.noise = perm_max, gain, offset, noise

    def forward(self, z):  # [B, T, C]
        if not self.training:
            return z
        b, t, c = z.shape
        dev = z.device
        ref = z[:, :1, :]

        # Loss of information: silent channels or channels from another window.
        p = self.low + (self.high - self.low) * torch.rand(b, 1, 1, device=dev)
        r = torch.rand(b, 1, c, device=dev)
        swapped = r < p * self.swap_share
        silent = (r < p) & ~swapped
        donor = torch.randint(0, b, (b, 1, c), device=dev).expand(b, t, c)
        z = torch.where(swapped, z.gather(0, donor), z)

        # Tuning migration: a random subset of channels is shuffled among itself.
        q = self.perm_max * torch.rand(b, 1, device=dev)
        sel = torch.rand(b, c, device=dev) < q
        pos = torch.arange(c, device=dev, dtype=z.dtype).expand(b, c) / c
        order_a = torch.argsort(torch.where(sel, torch.rand(b, c, device=dev), 2.0 + pos), dim=1)
        order_b = torch.argsort(torch.where(sel, pos, 2.0 + pos), dim=1)
        src = torch.empty_like(order_a).scatter_(1, order_b, order_a)
        z = z.gather(2, src.unsqueeze(1).expand(b, t, c))

        # Gain, offset and noise changes.
        gain = torch.exp(self.gain * torch.randn_like(ref))
        offset = self.offset * torch.randn_like(ref)
        sigma = self.noise * torch.rand(b, 1, 1, device=dev)
        z = z * gain + offset + sigma * torch.randn_like(z)
        z = z.masked_fill(silent, 0.0)
        # Keep the expected informative signal close to that of a clean window.
        return z / (1.0 - p)


class RidgeDrift(nn.Module):
    """Makes the Ridge trace unreliable in training, as it is on later days."""

    def __init__(self, drop=0.4, gain=0.35, offset=0.2):
        super().__init__()
        self.drop, self.gain, self.offset = drop, gain, offset

    def forward(self, r):  # [B, T, 2]
        if not self.training:
            return r
        ref = r[:, :1, :]
        gain = torch.exp(self.gain * torch.randn_like(ref))
        offset = self.offset * torch.randn_like(ref)
        keep = (torch.rand(r.shape[0], 1, 1, device=r.device) >= self.drop).to(r.dtype)
        return (r * gain + offset) * keep


class SpikeEncoder(nn.Module):
    """Low-rank spatial projection plus two channel-agnostic population cues."""

    def __init__(self, proj):
        super().__init__()
        self.drift = SpikeDrift()
        self.proj = nn.Linear(N_CH, proj)
        self.drop = nn.Dropout(0.1)

    def forward(self, z):
        z = self.drift(z)
        mean = 5.0 * z.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-4) - 1.0
        return torch.cat([self.drop(self.proj(z)), mean, rms], dim=-1)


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
        self.gru = nn.GRU(proj + 2 + (2 if use_ridge else 0), hidden, batch_first=True)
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
        self.hidden = nn.Linear((proj + 2) * len(spans), hidden)
        self.readout = GatedReadout(hidden, 0.25)

    def forward(self, z, ridge_trace):
        u = self.encoder(z)
        feat = torch.matmul(u.transpose(1, 2), self.basis).flatten(1)
        return self.readout(F.silu(self.hidden(feat)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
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
    # Squared error matches R2. Fast frames get a mild, capped extra weight.
    a = target.detach().abs()
    excess = (a - 1.0).clamp(0.0, 3.0)
    base = ((1.0 + 0.25 * excess) * (pred - target) ** 2).mean()
    # Extra cost only when a fast frame is undershot in its own direction.
    # Overshoot and slow frames are unaffected, so outputs are not inflated
    # uniformly.
    short = F.relu(a - torch.sign(target.detach()) * pred) * (a > 1.5).to(pred.dtype)
    return base + 0.2 * (excess * short ** 2).mean()
