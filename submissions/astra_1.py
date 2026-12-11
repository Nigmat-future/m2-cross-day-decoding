import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        # 整个窗口共享通道掩码，模拟跨日神经元信号变化。
        self.channel_drop = nn.Dropout1d(0.22)
        self.spatial = nn.Conv1d(96, 32, 1, bias=False)
        self.temporal = nn.Conv1d(32, 48, 3, bias=False)
        self.event_norm = nn.LayerNorm(48)
        self.feature_drop = nn.Dropout1d(0.12)

        self.gru = nn.GRU(32 + 48 + 8, 64, batch_first=True)

        self.readout = nn.Sequential(
            nn.Linear(64 + 8, 48),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 4),
        )

        # 从完整 Ridge 预测起步，逐渐学习方向修正和动态增益。
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        spikes = x[:, :96].clamp(-5.5, 5.5)
        ridge = x[:, 96:]

        # 40 ms 分箱，保留快速运动的时间分辨率。
        spikes = (spikes[:, :, ::2] + spikes[:, :, 1::2]) * math.sqrt(0.5)
        population = self.spatial(self.channel_drop(spikes))

        # 80 ms 线性通路保留群体活动幅度。
        amplitude = (
            population[:, :, 1:-1] + population[:, :, 2:]
        ) * math.sqrt(0.5)

        # 120 ms 非线性通路提取对整体放电强度变化更稳健的模式。
        events = self.temporal(population).transpose(1, 2)
        events = F.silu(self.event_norm(events)).transpose(1, 2)
        neural = self.feature_drop(torch.cat((amplitude, events), dim=1))

        # 对齐每个神经特征窗口的末端，提供速度、幅度和变化趋势。
        paired = 0.5 * (ridge[:, :, ::2] + ridge[:, :, 1::2])
        current = ridge[:, :, 5::2]
        smooth = paired[:, :, 2:]
        guide = torch.cat(
            (
                current,
                smooth.abs(),
                smooth - paired[:, :, :-2],
                current - smooth,
            ),
            dim=1,
        )

        sequence = torch.cat((neural, guide), dim=1).transpose(1, 2)
        _, hidden = self.gru(sequence)

        features = torch.cat((hidden[-1], guide[:, :, -1]), dim=1)
        correction, gain = self.readout(features).chunk(2, dim=-1)

        return ridge[:, :, -1] * (1.0 + torch.tanh(gain)) + correction


def loss(pred, target):
    # 均方误差主导，平滑增加高速区间的绝对误差惩罚。
    error = pred - target
    fast_weight = torch.sigmoid(4.0 * (target.abs() - 2.0))
    fast_error = F.smooth_l1_loss(pred, target, reduction="none", beta=0.5)
    return (error.square() + 0.35 * fast_weight * fast_error).mean()
