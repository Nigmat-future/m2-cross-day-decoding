import torch
import torch.nn as nn
import torch.nn.functional as F


class _Decoder(nn.Module):
    def __init__(self, offsets, drop, floor, population=False, ridge=False):
        super().__init__()
        self.offsets = offsets
        self.population = population
        self.use_ridge = ridge

        self.channel_drop = nn.Dropout1d(drop)
        self.spatial = nn.Linear(96, 32, bias=False)
        self.feature_drop = nn.Dropout1d(0.12)

        width = 32 * len(offsets) + (9 if population else 0)
        self.temporal = nn.Sequential(
            nn.Linear(width, 36),
            nn.LayerNorm(36, eps=floor),
            nn.SiLU(),
        )
        self.gru = nn.GRU(38 if ridge else 36, 40, batch_first=True)
        self.readout = nn.Sequential(
            nn.Linear(76, 40),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(40, 4),
        )
        nn.init.zeros_(self.readout[-1].bias)

    def _population_features(self, rates, length):
        # 群体均值、能量和跨时间内积均不依赖电极排列。
        # 窗口内统一缩放，减弱有效通道数量变化的影响。
        power = rates.square().mean(dim=1, keepdim=True)
        baseline = power.mean(dim=-1, keepdim=True)
        scale = torch.rsqrt(baseline + 0.08)
        z = rates * scale

        mean = 4.0 * z.mean(dim=1)
        energy = (2.0 * (power - baseline) * scale.square()).squeeze(1)

        a, b, c = [z[:, :, i:i + length] for i in self.offsets]
        features = [
            signal[:, i:i + length]
            for signal in (mean, energy)
            for i in self.offsets
        ]
        features.extend([
            3.0 * (a * b).mean(dim=1),
            3.0 * (b * c).mean(dim=1),
            3.0 * (a * c).mean(dim=1),
        ])
        return torch.stack(features, dim=-1)

    def forward(self, rates, ridge=None):
        if self.training:
            if self.population:
                # 同一窗口内替换部分电极的完整轨迹，模拟调谐变化。
                index = torch.randint(
                    96, (rates.size(0), 96, 1), device=rates.device
                )
                donor = rates.gather(1, index.expand_as(rates))
                replace = torch.rand_like(rates[:, :, :1]) < 0.14
                rates = torch.where(replace, donor, rates)

            gain = torch.empty_like(rates[:, :, :1]).uniform_(0.60, 1.40)
            rates = rates * gain

        length = rates.size(-1) - self.offsets[-1]
        z = self.spatial(self.channel_drop(rates).transpose(1, 2))
        z = self.feature_drop(z.transpose(1, 2)).transpose(1, 2)

        context = [z[:, i:i + length] for i in self.offsets]
        if self.population:
            context.append(self._population_features(rates, length))

        local = self.temporal(torch.cat(context, dim=-1))
        sequence = local

        if self.use_ridge:
            ridge = ridge[:, -length:]
            if self.training:
                gain = torch.empty_like(ridge[:, :1]).uniform_(0.55, 1.45)
                offset = 0.18 * torch.randn_like(ridge[:, :1])
                keep = torch.rand_like(ridge[:, :1, :1]) >= 0.40
                ridge = (ridge * gain + offset + 0.12 * torch.randn_like(ridge)) * keep

            # 限制 Ridge 对峰值幅度的直接影响。
            hint = 1.6 * torch.tanh(ridge / 1.4)
            sequence = torch.cat((local, hint), dim=-1)

        _, hidden = self.gru(sequence)
        state = torch.cat((hidden[-1], local[:, -1]), dim=-1)
        drive, activity = self.readout(state).chunk(2, dim=-1)
        return drive * (2.0 * torch.sigmoid(activity))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # 三条独立路径共 59,436 个可训练参数。
        self.medium = _Decoder((0, 2, 4), 0.30, 0.035)
        self.fast = _Decoder((0, 1, 2, 3), 0.24, 0.20, ridge=True)
        self.robust = _Decoder((0, 3, 6), 0.32, 0.025, population=True)

    def forward(self, x):
        spikes = x[:, :96]
        pairs = (spikes[:, :, ::2] + spikes[:, :, 1::2]) * 0.7071067811865476
        adjacent = pairs[:, :, :-1] + pairs[:, :, 1:]

        # 80 ms 路径保留放电幅度，软限制异常尖峰。
        medium = 5.0 * torch.tanh(adjacent * (0.7071067811865476 / 5.0))

        # 40 ms 路径保留快速变化，抑制持续高能量通道。
        energy = pairs.square().mean(dim=-1, keepdim=True)
        fast = pairs * torch.rsqrt(1.0 + 0.18 * energy)
        ridge = x[:, 96:, 1::2].transpose(1, 2)

        # 120 ms 路径部分去除局部基线，限制单个电极的影响。
        robust = (adjacent[:, :, :-1] + pairs[:, :, 2:]) * 0.5773502691896258
        robust = robust - 0.45 * robust.mean(dim=-1, keepdim=True)
        energy = robust.square().mean(dim=-1, keepdim=True)
        robust = robust * torch.rsqrt(0.65 + 0.55 * energy)

        predictions = torch.stack((
            self.medium(medium),
            self.fast(fast, ridge),
            self.robust(robust),
        ), dim=1)

        average = predictions.mean(dim=1)
        if self.training:
            # 每个样本随机强化一条路径，避免各路径依赖彼此补偿。
            index = torch.randint(3, (x.size(0), 1, 1), device=x.device)
            selected = predictions.gather(1, index.expand(-1, 1, 2)).squeeze(1)
            return torch.lerp(average, selected, 0.82)

        return average


def loss(pred, target):
    magnitude = target.abs()

    # ponytail: 用打乱后的大批次估计各输出的第 95 百分位。
    # 小批次估计波动较大，若提供训练集分位数可直接替换。
    k = max(1, round(target.size(0) * 0.05))
    threshold = magnitude.topk(k, dim=0).values[-1:]
    fast = torch.sigmoid(4.0 * (magnitude - threshold))

    squared = (pred - target).square()
    absolute = F.smooth_l1_loss(pred, target, reduction="none", beta=0.45)
    return (squared + (0.05 + 0.60 * fast) * absolute).mean()
