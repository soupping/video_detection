"""将 MMAction2 的 Kinetics-400 TSM 权重载入 torchvision ResNet-50。"""

import re
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50

WEIGHTS = Path('model/pretrained/tsm_imagenet-pretrained-r50_8xb16-1x1x8-50e_kinetics400-rgb_20220831-64d69186.pth')


def load_backbone(backbone, path):
    state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
    converted = {}
    for key, value in state.items():
        if not key.startswith('backbone.'):
            continue  # 丢弃 Kinetics 的 400 类分类头
        key = key.removeprefix('backbone.').replace('.net.', '.')
        key = key.replace('downsample.conv.', 'downsample.0.')
        key = key.replace('downsample.bn.', 'downsample.1.')
        key = re.sub(r'conv(\d)\.bn\.', r'bn\1.', key)
        key = key.replace('.conv.', '.')
        converted[key] = value
    backbone.load_state_dict(converted, strict=True)


class TemporalShift(nn.Module):
    def __init__(self, conv, frames):
        super().__init__()
        self.conv = conv
        self.frames = frames
        self.enabled = True

    def forward(self, x):
        if not self.enabled:
            return self.conv(x)
        # 只移动残差支路的通道。按视频分组，边界补零，避免不同片段互相泄漏。
        x = x.unflatten(0, (-1, self.frames))
        fold = x.size(2) // 8
        shifted = torch.empty_like(x)
        shifted[:, :-1, :fold] = x[:, 1:, :fold]
        shifted[:, -1, :fold] = 0
        shifted[:, 1:, fold:2*fold] = x[:, :-1, fold:2*fold]
        shifted[:, 0, fold:2*fold] = 0
        shifted[:, :, 2*fold:] = x[:, :, 2*fold:]
        return self.conv(shifted.flatten(0, 1))


# 从 split 开始逐项叠加，名称表示这一步新增的改动。
STAGES = ('tsm-conv', 'split', 'direction-map', 'signed', 'speed-map', 'absolute', 'three-heads')


def spatial_encoder(width):
    return nn.Sequential(
        nn.Conv2d(2048, width, 1, bias=False),
        nn.GroupNorm(32, width),
        nn.GELU(),
        nn.Conv2d(width, width, 3, padding=1, bias=False),
        nn.GroupNorm(32, width),
        nn.GELU(),
    )


class MotionEncoder(nn.Module):
    """先做逐帧空间卷积，再在每个空间位置上提取时序特征。"""

    def __init__(self, difference, variant='standard'):
        super().__init__()
        self.difference = difference
        self.variant = variant
        self.spatial = spatial_encoder(256)
        self.temporal = nn.Sequential(
            nn.Conv3d(256, 256, (3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.GroupNorm(32, 256),
            nn.GELU(),
        )

    def _pool(self, x):
        x = self.temporal(x.transpose(1, 2))
        if self.variant in ('max-pool', 'multiscale-max'):
            return x.amax((3, 4)).mean(2)
        return x.mean((2, 3, 4))

    def forward(self, maps):
        x = self.spatial(maps.flatten(0, 1)).unflatten(0, maps.shape[:2])
        if self.variant in ('multiscale', 'multiscale-max'):
            # 同一套时间卷积处理三个实际间隔，不对短序列补帧。
            features = []
            for lag in (1, 2, 4):
                delta = (x[:, lag:] - x[:, :-lag]).abs()
                features.append(self._pool(delta))
            return torch.cat(features, dim=1)
        if self.difference:
            x = x.diff(dim=1)
            if self.difference == 'absolute':
                x = x.abs()
        return self._pool(x)


def build_backbone(frames, weights=WEIGHTS, tsm=True):
    """构造可复用的 ResNet-50 TSM 骨干。每个专家持有自己的实例。"""
    net = resnet50(weights=None)
    net.fc = nn.Identity()
    if weights is not None:
        load_backbone(net, weights)
    if tsm:
        for stage in (net.layer1, net.layer2, net.layer3, net.layer4):
            for block in stage:
                block.conv1 = TemporalShift(block.conv1, frames)
    return net


class VideoModel(nn.Module):
    def __init__(self, classes, frames=8, arch='tsm-conv', weights=WEIGHTS, *, speed_head='standard'):
        super().__init__()
        if speed_head != 'standard' and arch != 'absolute':
            raise ValueError('速度头消融需要 --arch absolute')
        self.backbone = build_backbone(frames, weights, tsm=arch != 'mean')
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))
        self.action = nn.Sequential(nn.Dropout(0.5), nn.Linear(2048, classes))
        self.temporal = None
        width = 2048
        if arch in STAGES:
            width = 256
            self.temporal = nn.Sequential(nn.Conv1d(2048, width, 3, padding=1), nn.GELU())
        self.direction = nn.Linear(width, 2)
        self.speed = nn.Linear(width, 3)
        self.direction_encoder = None
        self.action_encoder = None
        self.speed_encoder = None
        if arch in STAGES:
            # 保留原版初始化后的随机数状态，避免消融组改变训练集抽样顺序。
            with torch.random.fork_rng(devices=[]):
                self._add_branches(STAGES.index(arch), classes, speed_head)
                if speed_head in ('multiscale', 'multiscale-max'):
                    self.speed = nn.Linear(3 * width, 3)

    def _add_branches(self, stage, classes, speed_head):
        if stage == STAGES.index('split'):
            # 初始输出与共享头完全一致，但两组参数可分别更新。
            self.direction_encoder = deepcopy(self.temporal)
        if stage >= STAGES.index('direction-map'):
            mode = 'signed' if stage >= STAGES.index('signed') else None
            self.direction_encoder = MotionEncoder(mode)
        if stage >= STAGES.index('speed-map'):
            self.temporal = None
            mode = 'absolute' if stage >= STAGES.index('absolute') else None
            self.speed_encoder = MotionEncoder(mode, speed_head)
        if stage >= STAGES.index('three-heads'):
            self.action_encoder = spatial_encoder(512)
            self.action = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, classes))


    def forward(self, video):
        batch, frames = video.shape[:2]
        x = (video.flatten(0, 1) - self.mean) / self.std
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        maps = x.unflatten(0, (batch, frames))
        if self.action_encoder is not None:
            action = self.action_encoder(x).unflatten(0, (batch, frames)).mean((1, 3, 4))
        else:
            features = net.avgpool(x).view(batch, frames, 2048)
            action = features.mean(1)

        if self.speed_encoder is not None:
            speed = self.speed_encoder(maps)
        elif self.temporal is not None:
            speed = self.temporal(features.transpose(1, 2)).mean(2)
        else:
            speed = action

        if isinstance(self.direction_encoder, MotionEncoder):
            direction = self.direction_encoder(maps)
        elif self.direction_encoder is not None:
            direction = self.direction_encoder(features.transpose(1, 2)).mean(2)
        else:
            direction = speed
        return self.action(action), self.direction(direction), self.speed(speed)
