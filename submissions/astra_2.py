import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.channel_drop = nn.Dropout1d(0.22)
        self.spatial = nn.Linear(96, 40, bias=False)
        self.feature_drop = nn.Dropout1d(0.15)

        # 共享空间投影，联合提取三个连续的 80 ms 时间段。
        self.temporal = nn.Linear(120, 48, bias=False)
        self.gru = nn.GRU(50, 64, batch_first=True)

        self.readout = nn.Sequential(
            nn.Linear(64 + 48 + 8, 64),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(64, 4),
        )

        # 初始预测接近 Ridge，保留残差分支的梯度。
        with torch.no_grad():
            self.readout[-1].weight.mul_(0.25)
            self.readout[-1].bias.zero_()

    def forward(self, x):
        # 80 ms 滑动平均，步长 40 ms，恢复近似单位噪声尺度。
        rates = F.avg_pool1d(x[:, :96], kernel_size=4, stride=2) * 2.0
        rates = rates * torch.rsqrt(1.0 + rates.square() / 64.0)

        # 同一窗口共享丢弃掩码，模拟跨日通道可靠性变化。
        rates = self.channel_drop(rates)
        z = self.spatial(rates.transpose(1, 2))
        z = self.feature_drop(z.transpose(1, 2)).transpose(1, 2)

        # 每个局部特征覆盖 240 ms，共 11 个因果时间点。
        local = self.temporal(torch.cat(
            (z[:, 4:], z[:, 2:-2], z[:, :-4]), dim=-1
        ))
        local = 3.0 * torch.tanh(local / 3.0)

        ridge = x[:, 96:, 11::2].transpose(1, 2)

        if self.training:
            # Ridge 来自训练集内拟合，适度削弱训练时的依赖。
            keep = torch.rand_like(ridge[:, :1, :1]) >= 0.12
            gain = torch.empty_like(ridge[:, :1]).uniform_(0.85, 1.15)
            ridge = ridge * gain * keep

        _, hidden = self.gru(torch.cat((local, 2.0 * ridge), dim=-1))

        current = ridge[:, -1]
        previous = ridge[:, -3]
        earlier = ridge[:, -5]

        motion = torch.cat((
            current,
            current.abs(),
            current - previous,
            previous - earlier,
        ), dim=-1)

        features = torch.cat(
            (hidden[-1], local[:, -1], 2.0 * motion), dim=-1
        )
        correction, gate = self.readout(features).chunk(2, dim=-1)

        # 独立调节两个输出的增益，允许静止抑制和峰值放大。
        return current * (2.0 * torch.sigmoid(gate)) + correction


def loss(pred, target):
    error = pred - target

    # ponytail: 未提供训练集分位数，用标准化幅值平滑近似快速帧。
    fast = torch.sigmoid(4.0 * (target.abs() - 2.0))
    tail = F.smooth_l1_loss(pred, target, reduction="none", beta=0.5)

    return (error.square() + 0.4 * fast * tail).mean()
