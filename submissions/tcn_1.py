"""Project control, separate from both CLI entries. All windows end at the prediction frame."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel_drop = nn.Dropout1d(0.2)
        self.spatial = nn.Conv1d(96, 48, 1)
        # 16 个时间步，每层只使用当前及更早的时间步，最后保留一个输出。
        self.temporal = nn.ModuleList(nn.Conv1d(48, 96, 2, dilation=d) for d in (1, 2, 4, 8))
        self.head = nn.Sequential(nn.Linear(54, 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 4))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        spikes = F.avg_pool1d(x[:, :96], 2)
        h = self.spatial(self.channel_drop(4*torch.tanh(spikes/4)))
        for conv in self.temporal:
            u = F.glu(conv(h), dim=1)
            h = h[:, :, -u.size(2):] + F.dropout(u, 0.15, training=self.training)
        r = x[:, 96:]
        prior = r[:, :, -1]
        trend = prior - r[:, :, -6:-1].mean(2)
        delta, gain = self.head(torch.cat([h[:, :, -1], prior, prior.abs(), trend], 1)).chunk(2, 1)
        return prior * (1 + gain.tanh()) + delta


def loss(pred, target):
    return ((1 + 0.35*torch.sigmoid((target.abs()-2)*3)) * (pred-target).square()).mean()
