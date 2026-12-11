import torch
import torch.nn as nn
import torch.nn.functional as F


class _Decoder(nn.Module):
    def __init__(self, offsets, drop, floor, drift, auxiliary):
        super().__init__()
        self.offsets = offsets
        self.drift = drift
        self.channel_drop = nn.Dropout1d(drop)
        self.spatial = nn.Linear(96, 30, bias=False)
        self.feature_drop = nn.Dropout1d(0.12)
        self.temporal = nn.Linear(30 * len(offsets), 36)
        self.norm = nn.LayerNorm(36, eps=floor)
        self.gru = nn.GRU(36 + auxiliary, 40, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(76, 40),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(40, 4),
        )
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, rates, auxiliary):
        if self.training:
            if self.drift:
                # 每个窗口独立采样调谐漂移程度，保留完整的电极时间轨迹。
                probability = self.drift * torch.rand_like(rates[:, :1, :1])
                replace = torch.rand_like(rates[:, :, :1]) < probability
                index = torch.randint(
                    96, (rates.size(0), 96, 1), device=rates.device
                )
                donor = rates.gather(1, index.expand_as(rates))
                rates = torch.where(replace, donor, rates)

            gain = torch.empty_like(rates[:, :, :1]).uniform_(0.55, 1.45)
            rates = rates * gain

        z = self.spatial(self.channel_drop(rates).transpose(1, 2))
        z = self.feature_drop(z.transpose(1, 2)).transpose(1, 2)
        length = z.size(1) - self.offsets[-1]
        context = torch.cat(
            [z[:, i:i + length] for i in self.offsets], dim=-1
        )
        raw = self.temporal(context)

        # 层归一化保留方向，窗口内相对能量补回短时峰值信息。
        power = raw.square().mean(dim=-1, keepdim=True)
        baseline = power.mean(dim=1, keepdim=True)
        contrast = (power - baseline) / (power + baseline + 0.08)
        local = F.silu(self.norm(raw)) * (1.0 + 0.45 * contrast)

        sequence = torch.cat((local, auxiliary[:, -length:]), dim=-1)
        _, hidden = self.gru(sequence)
        state = torch.cat((hidden[-1], local[:, -1]), dim=-1)
        drive, activity = self.readout(state).chunk(2, dim=-1)
        return drive * (2.0 * torch.sigmoid(activity))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # 三条独立路径共 59,976 个可训练参数。
        self.medium = _Decoder((0, 2, 4), 0.30, 0.035, 0.22, 9)
        self.fast = _Decoder((0, 1, 2, 3), 0.26, 0.20, 0.0, 2)
        self.robust = _Decoder((0, 3, 6), 0.32, 0.025, 0.54, 9)

    def _population(self, features):
        features = 2.5 * torch.tanh(features / 2.5)
        if self.training:
            gain = torch.empty_like(features[:, :1]).uniform_(0.75, 1.25)
            keep = torch.rand_like(features[:, :1, :1]) >= 0.14
            features = features * gain * keep
        return features

    def _short_stats(self, pairs):
        # 相邻两个 40 ms 区间的内积估计持续放电，
        # 减弱单个区间内随机尖峰对群体能量的影响。
        z = pairs * torch.rsqrt(0.70 + 0.35 * pairs.square().mean(-1, True))
        z = z * torch.rsqrt(0.10 + z.square().mean((1, 2), keepdim=True))
        a, b = z[:, :, :-1], z[:, :, 1:]
        mean = 2.8 * (a + b).mean(dim=1)
        power = 0.5 * (a.square() + b.square()).mean(dim=1)
        energy = 2.0 * (power - power.mean(dim=1, keepdim=True))
        coherence = 3.0 * (a * b).mean(dim=1)
        stats = torch.stack((mean, energy, coherence), dim=-1)
        return self._population(torch.cat(
            (stats[:, :-4], stats[:, 2:-2], stats[:, 4:]), dim=-1
        ))

    def _long_stats(self, rates):
        # 三个不重叠的 120 ms 区间提供群体均值和时间 Gram 矩阵。
        power = rates.square().mean(dim=1, keepdim=True)
        baseline = power.mean(dim=-1, keepdim=True)
        scale = torch.rsqrt(baseline + 0.08)
        z = rates * scale
        mean = 4.0 * z.mean(dim=1)
        energy = (2.0 * (power - baseline) * scale.square()).squeeze(1)
        a, b, c = z[:, :, :-6], z[:, :, 3:-3], z[:, :, 6:]
        stats = torch.stack((
            mean[:, :-6], mean[:, 3:-3], mean[:, 6:],
            energy[:, :-6], energy[:, 3:-3], energy[:, 6:],
            3.0 * (a * b).mean(dim=1),
            3.0 * (b * c).mean(dim=1),
            3.0 * (a * c).mean(dim=1),
        ), dim=-1)
        return self._population(stats)

    def forward(self, x):
        spikes = x[:, :96]
        pairs = (spikes[:, :, ::2] + spikes[:, :, 1::2]) * 0.7071067811865476
        adjacent = pairs[:, :, :-1] + pairs[:, :, 1:]

        medium = 5.0 * torch.tanh(adjacent * (0.7071067811865476 / 5.0))
        short_stats = self._short_stats(pairs)

        energy = pairs.square().mean(dim=-1, keepdim=True)
        fast = pairs * torch.rsqrt(1.0 + 0.18 * energy)
        ridge = x[:, 96:, 1::2].transpose(1, 2)
        if self.training:
            gain = torch.empty_like(ridge[:, :1]).uniform_(0.50, 1.50)
            offset = 0.18 * torch.randn_like(ridge[:, :1])
            keep = torch.rand_like(ridge[:, :1, :1]) >= 0.40
            ridge = (ridge * gain + offset + 0.12 * torch.randn_like(ridge)) * keep
        hint = 1.6 * torch.tanh(ridge / 1.4)

        robust = (adjacent[:, :, :-1] + pairs[:, :, 2:]) * 0.5773502691896258
        robust = robust - 0.45 * robust.mean(dim=-1, keepdim=True)
        energy = robust.square().mean(dim=-1, keepdim=True)
        robust = robust * torch.rsqrt(0.65 + 0.55 * energy)
        long_stats = self._long_stats(robust)

        # 群体共同变化由独立统计量保留，空间投影侧重电极间差异。
        robust = robust - 0.65 * robust.mean(dim=1, keepdim=True)

        predictions = torch.stack((
            self.medium(medium, short_stats),
            self.fast(fast, hint),
            self.robust(robust, long_stats),
        ), dim=1)

        average = predictions.mean(dim=1)
        if self.training:
            index = torch.randint(3, (x.size(0), 1, 1), device=x.device)
            selected = predictions.gather(1, index.expand(-1, 1, 2)).squeeze(1)
            return torch.lerp(average, selected, 0.82)
        return average


def loss(pred, target):
    magnitude = target.abs()

    # ponytail: 用大批次估计各输出的训练集分位数，小批次时估计波动较大。
    k = max(1, round(target.size(0) * 0.05))
    threshold = magnitude.topk(k, dim=0).values[-1:]
    fast = torch.sigmoid(4.0 * (magnitude - threshold))

    squared = (pred - target).square()
    absolute = F.smooth_l1_loss(pred, target, reduction="none", beta=0.45)

    # 仅在方向正确且已有明显运动证据时加强峰值欠估惩罚。
    # 权重停止梯度，避免模型通过降低预测幅度逃避惩罚。
    directional = pred * target.sign()
    confidence = torch.sigmoid(3.0 * (directional.detach() - 0.80))
    deficit = F.relu(magnitude - directional)
    shortfall = F.smooth_l1_loss(
        deficit, torch.zeros_like(deficit), reduction="none", beta=0.55
    )

    return (
        squared
        + (0.06 + 0.30 * fast) * absolute
        + 0.95 * fast * confidence * shortfall
    ).mean()
