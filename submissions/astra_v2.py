import torch
import torch.nn as nn
import torch.nn.functional as F


class _Decoder(nn.Module):
    def __init__(self, taps, spacing, channel_drop, norm_floor, use_ridge):
        super().__init__()
        self.spacing = spacing
        self.span = 1 + (taps - 1) * spacing
        self.use_ridge = use_ridge

        self.channel_drop = nn.Dropout1d(channel_drop)
        self.spatial = nn.Linear(96, 40, bias=False)
        self.feature_drop = nn.Dropout1d(0.12)

        self.temporal = nn.Sequential(
            nn.Linear(40 * taps, 48),
            # 保留低活动时的幅度差异，限制异常群体活动的影响。
            nn.LayerNorm(48, eps=norm_floor),
            nn.SiLU(),
        )

        self.gru = nn.GRU(50 if use_ridge else 48, 48, batch_first=True)

        self.readout = nn.Sequential(
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(48, 4),
        )

        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, rates, ridge=None):
        if self.training:
            # 每个通道在整个窗口内共享增益，模拟跨日响应变化。
            gain = torch.empty_like(rates[:, :, :1]).uniform_(0.65, 1.35)
            rates = rates * gain

        rates = self.channel_drop(rates)
        z = self.spatial(rates.transpose(1, 2))
        z = self.feature_drop(z.transpose(1, 2)).transpose(1, 2)

        # 直接拼接时间片，避免膨胀卷积。
        length = z.size(1) - self.span + 1
        context = torch.cat(
            [z[:, i:i + length] for i in range(0, self.span, self.spacing)],
            dim=-1,
        )
        local = self.temporal(context)

        if self.use_ridge:
            if self.training:
                # 模拟 Ridge 的增益漂移、基线偏移和估计误差。
                gain = torch.empty_like(ridge[:, :1]).uniform_(0.65, 1.35)
                offset = 0.12 * torch.randn_like(ridge[:, :1])
                noise = 0.10 * torch.randn_like(ridge)
                keep = torch.rand_like(ridge[:, :1, :1]) >= 0.30
                ridge = (ridge * gain + offset + noise) * keep

            # Ridge 仅参与时序状态估计，避免直接残差造成漂移放大。
            hint = 3.0 * torch.tanh(ridge / 1.8)
            sequence = torch.cat((local, hint), dim=-1)
        else:
            sequence = local

        _, hidden = self.gru(sequence)
        features = torch.cat((hidden[-1], local[:, -1]), dim=-1)
        drive, activity = self.readout(features).chunk(2, dim=-1)

        # 独立调节两个输出的运动增益，允许静止抑制和峰值放大。
        return drive * (2.0 * torch.sigmoid(activity))


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        # 80 ms 平滑，240 ms 局部感受野，完全独立于 Ridge。
        self.slow = _Decoder(
            taps=3,
            spacing=2,
            channel_drop=0.28,
            norm_floor=0.025,
            use_ridge=False,
        )

        # 40 ms 分辨率，160 ms 局部感受野，保留更多瞬时信息。
        self.fast = _Decoder(
            taps=4,
            spacing=1,
            channel_drop=0.24,
            norm_floor=0.25,
            use_ridge=True,
        )

    def forward(self, x):
        spikes = x[:, :96]
        pairs = spikes[:, :, ::2] + spikes[:, :, 1::2]

        slow_rates = 0.5 * (pairs[:, :, :-1] + pairs[:, :, 1:])
        slow_rates = 5.5 * torch.tanh(slow_rates / 5.5)

        fast_rates = pairs * 0.7071067811865476

        # 温和抑制窗口内持续异常活跃的通道，保留瞬时峰值。
        energy = fast_rates.square().mean(dim=-1, keepdim=True)
        fast_rates = fast_rates * torch.rsqrt(1.0 + 0.20 * energy)

        ridge = x[:, 96:, 7::2].transpose(1, 2)

        slow_pred = self.slow(slow_rates)
        fast_pred = self.fast(fast_rates, ridge)

        if self.training:
            # 随机改变分支权重，使两条路径都能独立完成解码。
            mix = torch.empty_like(slow_pred[:, :1]).bernoulli_(0.5)
            return torch.lerp(slow_pred, fast_pred, 0.1 + 0.8 * mix)

        return 0.5 * (slow_pred + fast_pred)


def loss(pred, target):
    error = pred - target
    magnitude = target.abs()

    # ponytail: 用打乱后的大批次估计各输出的训练集第 95 百分位。
    # 小批次估计波动较大，若接口提供全训练集分位数，可直接替换。
    k = max(1, round(target.size(0) * 0.05))
    threshold = magnitude.topk(k, dim=0).values[-1:]
    fast = torch.sigmoid(4.0 * (magnitude - threshold))

    absolute = F.smooth_l1_loss(pred, target, reduction="none", beta=0.45)

    # 均方误差维持整体校准，额外的平滑绝对误差强调快速运动。
    return (error.square() + (0.08 + 0.65 * fast) * absolute).mean()
