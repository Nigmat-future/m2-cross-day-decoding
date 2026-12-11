import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.channel_drop = nn.Dropout1d(0.25)
        self.spatial = nn.Linear(96, 32, bias=False)

        self.motion = nn.Sequential(
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.feature_drop = nn.Dropout1d(0.15)

        self.temporal = nn.GRU(
            input_size=74,
            hidden_size=48,
            batch_first=True,
        )

        self.readout = nn.Sequential(
            nn.Linear(88, 48),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(48, 4),
        )

        # 初始预测严格保留 Ridge，随后学习动态增益和加性修正。
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        spikes = x[:, :96].clamp(-6.0, 6.0)
        ridge = x[:, 96:].transpose(1, 2)

        if self.training:
            # 同一窗口共享增益和偏移，模拟跨日标定变化。
            gain = 1.0 + 0.08 * torch.randn_like(ridge[:, :1])
            shift = 0.035 * torch.randn_like(ridge[:, :1])
            ridge = ridge * gain + shift

        # 80 ms 重叠积分，步长 40 ms，按白噪声方差缩放。
        pairs = spikes[:, :, 0::2] + spikes[:, :, 1::2]
        rates = 0.5 * (pairs[:, :, 1:] + pairs[:, :, :-1])

        # 相邻非重叠窗口的同通道乘积提供持续放电强度信息。
        recent = rates[:, :, 2:]
        previous = rates[:, :, :-2]
        population = torch.stack(
            (
                recent.mean(dim=1),
                (recent * previous).mean(dim=1),
            ),
            dim=-1,
        )
        population = (5.0 * population).clamp(-4.0, 4.0)

        # 全窗口共享通道掩码，减少对特定电极的依赖。
        if self.training:
            rates = self.channel_drop(rates) * math.sqrt(0.75)

        spatial = self.spatial(rates.transpose(1, 2))
        current = spatial[:, 2:]
        earlier = spatial[:, :-2]

        # 保留未归一化幅度，同时提取对整体增益变化较稳健的运动模式。
        motion = self.motion(torch.cat((current, earlier), dim=-1))
        neural = torch.cat((current, motion), dim=-1)
        neural = self.feature_drop(neural.transpose(1, 2)).transpose(1, 2)

        ridge40 = 0.5 * (ridge[:, 0::2] + ridge[:, 1::2])
        ridge80 = 0.5 * (ridge40[:, 1:] + ridge40[:, :-1])
        instant = ridge[:, 7::2]
        smooth = ridge80[:, 2:]
        trend = smooth - ridge80[:, :-2]

        guidance = torch.cat(
            (
                1.7 * instant,
                1.7 * smooth,
                1.5 * trend,
                1.7 * smooth.abs(),
            ),
            dim=-1,
        )

        sequence = torch.cat((neural, guidance, population), dim=-1)
        _, hidden = self.temporal(sequence)

        context = torch.cat(
            (hidden[-1], neural[:, -1, 32:], guidance[:, -1]),
            dim=-1,
        )
        offset, gain = self.readout(context).chunk(2, dim=-1)

        return ridge[:, -1] * (1.0 + torch.tanh(gain)) + offset


def loss(pred, target):
    squared_error = (pred - target).square()
    absolute_error = F.smooth_l1_loss(
        pred, target, reduction="none", beta=0.35
    )

    # ponytail: 无训练集分位数输入，用标准化速度的软阈值近似快速帧。
    fast = torch.sigmoid(5.0 * (target.abs() - 1.8))
    return (squared_error + 0.5 * fast * absolute_error).mean()
