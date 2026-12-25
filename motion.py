"""阶段三候选结构：多尺度运动分支、反序等变损失和倍速有序损失。"""

import torch
from torch import nn
from torch.nn import functional as F

from clips import SPEEDS


class SpatialEncoder(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, width, 1, bias=False),
            nn.GroupNorm(32, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(32, width),
            nn.GELU(),
        )

    def forward(self, x):
        return self.layers(x)


class TemporalAttentionPool(nn.Module):
    """给每个时间位置打分并加权求和，保留片段中更有判别力的时刻。"""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Linear(width, 1)

    def forward(self, x):
        weights = self.score(x).softmax(dim=1)
        return (weights * x).sum(dim=1)


class MultiScaleMotionEncoder(nn.Module):
    """layer3/layer4 多尺度空间特征 + 多间隔时间差分 + 时间注意力池化。"""

    def __init__(self, difference, width3=128, width4=256, lags=(1, 2, 4)):
        super().__init__()
        if difference not in ('signed', 'absolute'):
            raise ValueError(f'未知差分类型：{difference}')
        self.difference = difference
        self.lags = tuple(lags)
        self.spatial3 = SpatialEncoder(1024, width3)
        self.spatial4 = SpatialEncoder(2048, width4)
        self.temporal3 = nn.Sequential(
            nn.Conv3d(width3, width3, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.GroupNorm(32, width3),
            nn.GELU(),
        )
        self.temporal4 = nn.Sequential(
            nn.Conv3d(width4, width4, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.GroupNorm(32, width4),
            nn.GELU(),
        )
        self.pool3 = TemporalAttentionPool(width3)
        self.pool4 = TemporalAttentionPool(width4)
        self.width = (width3 + width4) * len(self.lags)

    def _branch(self, spatial, temporal, pool, maps):
        x = spatial(maps.flatten(0, 1)).unflatten(0, maps.shape[:2])
        features = []
        for lag in self.lags:
            if x.size(1) <= lag:
                continue
            delta = x[:, lag:] - x[:, :-lag]
            if self.difference == 'absolute':
                delta = delta.abs()
            # 时间卷积在时间维上保持长度，随后在空间维平均并做时间注意力池化。
            y = temporal(delta.transpose(1, 2)).mean((3, 4)).transpose(1, 2)
            features.append(pool(y))
        return torch.cat(features, dim=1)

    def _branch_sequence(self, spatial, temporal, maps):
        x = spatial(maps.flatten(0, 1)).unflatten(0, maps.shape[:2])
        frames = x.size(1)
        features = []
        for lag in self.lags:
            if frames <= lag:
                continue
            delta = x[:, lag:] - x[:, :-lag]
            if self.difference == 'absolute':
                delta = delta.abs()
            y = temporal(delta.transpose(1, 2)).mean((3, 4)).transpose(1, 2)
            # 把每个间隔的特征对齐到起点时间，尾部补零以保持 T 个时间步。
            y = F.pad(y.transpose(1, 2), (0, lag)).transpose(1, 2)
            features.append(y)
        return torch.cat(features, dim=2)

    def forward_sequence(self, maps3, maps4):
        return torch.cat([
            self._branch_sequence(self.spatial3, self.temporal3, maps3),
            self._branch_sequence(self.spatial4, self.temporal4, maps4)], dim=2)

    def forward(self, maps3, maps4):
        return torch.cat([self._branch(self.spatial3, self.temporal3, self.pool3, maps3),
                          self._branch(self.spatial4, self.temporal4, self.pool4, maps4)], dim=1)


class FlowEncoder(nn.Module):
    """轻量 3D 光流分支：输入连续帧的光流幅值，输出速度相关的运动特征。"""

    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 32, (3, 5, 5), (1, 2, 2), (1, 2, 2), bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv3d(32, 64, (3, 3, 3), (1, 2, 2), (1, 1, 1), bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv3d(64, width, (3, 3, 3), (1, 2, 2), (1, 1, 1), bias=False),
            nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.GroupNorm(8, width), nn.GELU(),
        )
        self.pool = TemporalAttentionPool(width)
        self.width = width

    def forward_sequence(self, flow):
        # flow: [B, F, 1, H, W] -> [B, F, width]
        x = self.net(flow.permute(0, 2, 1, 3, 4))
        return x.mean((3, 4)).transpose(1, 2)

    def forward(self, flow):
        return self.pool(self.forward_sequence(flow))


def reverse_equivariance_loss(logits, targets):
    """同一片段正放和倒放的预测概率应当互换；仅用于方向配对训练。"""
    if logits.size(0) % 2 or logits.size(1) != 2:
        return logits.sum() * 0
    probs = logits.float().softmax(dim=-1).view(-1, 2, 2)
    target = targets.view(-1, 2)
    valid = target[:, 0] != target[:, 1]
    if not valid.any():
        return logits.sum() * 0
    swapped = probs[valid, 1].flip(-1)
    return F.mse_loss(probs[valid, 0], swapped)


def speed_ordinal_loss(logits, targets, margin=0.2):
    """连续速度期望回归，加上同源配对中较快片段应得到更高速度分数。"""
    speeds = torch.tensor(SPEEDS, device=logits.device, dtype=torch.float32)
    probs = logits.float().softmax(dim=-1)
    expected = probs @ speeds
    regression = F.mse_loss(expected, speeds[targets])
    if logits.size(0) % 2:
        return regression
    expected = expected.view(-1, 2)
    target_speed = speeds[targets].view(-1, 2)
    sign = (target_speed[:, 0] - target_speed[:, 1]).sign()
    rank = F.relu(margin - sign * (expected[:, 0] - expected[:, 1])).mean()
    return regression + rank
