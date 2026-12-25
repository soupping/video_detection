"""三个独立专家：动作、正倒放、倍速。每个专家有自己的 ResNet-50 TSM 骨干和任务头。"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from clips import (Clips, SPEEDS, SPEED_IDS, STATES, collate, hmdb_test, hmdb_train, optical_flow,
                   read_time_varying_clip, ucf_split)
from motion import FlowEncoder, MultiScaleMotionEncoder, reverse_equivariance_loss, speed_ordinal_loss
from network import MotionEncoder, WEIGHTS, build_backbone

TASK_INDEX = {'action': 0, 'direction': 1, 'speed': 2}
TASK_CLASSES = {'direction': 2, 'speed': 3}
SMOKE_SIZE = 24


def task_classes(args):
    return args.classes if args.task == 'action' else TASK_CLASSES[args.task]


class Expert(nn.Module):
    """单个任务一个模型，不共享骨干参数。"""

    def __init__(self, task, classes, frames=16, weights=WEIGHTS, speed_head='standard',
                 motion_multiscale=False, head_mlp=False, flow=False, flow_size=224,
                 time_varying=False):
        super().__init__()
        if task not in TASK_INDEX:
            raise ValueError(f'未知任务：{task}')
        if flow and task != 'speed':
            raise ValueError('--flow 只适用于 speed 专家')
        if flow and speed_head != 'standard':
            raise ValueError('--flow 不能与 --speed-head 同时使用')
        if speed_head != 'standard' and task != 'speed':
            raise ValueError('--speed-head 只适用于 speed 专家')
        if motion_multiscale and task == 'action':
            raise ValueError('--motion-multiscale 只适用于 direction/speed 专家')
        if motion_multiscale and speed_head != 'standard':
            raise ValueError('--motion-multiscale 不能与 --speed-head 同时使用')
        if time_varying and task != 'speed':
            raise ValueError('--time-varying 只适用于 speed 专家')
        if time_varying and not motion_multiscale:
            raise ValueError('--time-varying 需要 --motion-multiscale')
        self.task = task
        self.frames = frames
        self.motion_multiscale = motion_multiscale
        self.backbone = build_backbone(frames, weights, tsm=True)
        self.flow = flow
        self.flow_size = flow_size
        self.time_varying = time_varying
        self.flow_encoder = None
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))
        if task == 'action':
            if head_mlp:
                self.head = nn.Sequential(
                    nn.LayerNorm(2048), nn.Dropout(0.5), nn.Linear(2048, 512),
                    nn.GELU(), nn.Dropout(0.3), nn.Linear(512, classes))
            else:
                self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(2048, classes))
        elif task == 'direction':
            self.encoder = (MultiScaleMotionEncoder('signed') if motion_multiscale
                            else MotionEncoder('signed'))
            width = self.encoder.width if motion_multiscale else 256
            self.head = (nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                       nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 2))
                         if head_mlp else nn.Linear(width, 2))
        else:
            self.encoder = (MultiScaleMotionEncoder('absolute') if motion_multiscale
                            else MotionEncoder('absolute', speed_head))
            width = (self.encoder.width if motion_multiscale else
                     256 * (3 if speed_head in ('multiscale', 'multiscale-max') else 1))
            if flow:
                self.flow_encoder = FlowEncoder()
                self.rgb_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU())
                self.flow_proj = nn.Sequential(
                    nn.LayerNorm(self.flow_encoder.width),
                    nn.Linear(self.flow_encoder.width, 128), nn.GELU())
                fused = 256 + 128
                self.head = (nn.Sequential(
                    nn.LayerNorm(fused), nn.Linear(fused, 128), nn.GELU(),
                    nn.Dropout(0.2), nn.Linear(128, 3))
                    if head_mlp else nn.Sequential(nn.Dropout(0.2), nn.Linear(fused, 3)))
            else:
                self.head = (nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                           nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 3))
                             if head_mlp else nn.Linear(width, 3))

    def forward(self, video, flow=None):
        batch, frames = video.shape[:2]
        x = (video.flatten(0, 1) - self.mean) / self.std
        if self.task == 'action':
            features = self.backbone(x).view(batch, frames, 2048).mean(1)
            return self.head(features)
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer2(net.layer1(x))
        if self.motion_multiscale:
            maps3 = net.layer3(x)
            maps4 = net.layer4(maps3)
            maps3 = maps3.unflatten(0, (batch, frames))
            maps4 = maps4.unflatten(0, (batch, frames))
            features = (self.encoder.forward_sequence(maps3, maps4) if self.time_varying
                        else self.encoder(maps3, maps4))
        else:
            x = net.layer4(net.layer3(x))
            maps = x.unflatten(0, (batch, frames))
            features = self.encoder(maps)
        if self.flow:
            if flow is None:
                raise ValueError('光流专家需要同时输入光流')
            if self.time_varying:
                flow_features = self.flow_encoder.forward_sequence(flow)
                features = torch.cat([self.rgb_proj(features),
                                      self.flow_proj(flow_features)], dim=-1)
            else:
                features = torch.cat([self.rgb_proj(features),
                                      self.flow_proj(self.flow_encoder(flow))], dim=1)
        return self.head(features)


class TimeVaryingClips(Dataset):
    """帧间速度独立变化的训练片段，返回逐帧速度标签。"""

    def __init__(self, entries, frames, size, flow=False, flow_size=224, per_frame_crop=False):
        self.entries = entries
        self.frames = frames
        self.size = size
        self.flow = flow
        self.flow_size = flow_size
        self.per_frame_crop = per_frame_crop

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, _ = self.entries[index]
        direction = random.randrange(2)
        result = read_time_varying_clip(path, self.frames, self.size, direction, SPEED_IDS,
                                        per_frame_crop=self.per_frame_crop)
        if result is None:
            return None
        images, labels = result
        if self.flow:
            flow = optical_flow(images.unsqueeze(0), self.flow_size).squeeze(0)
            return images, labels, flow
        return images, labels


def collate_time_varying(samples):
    valid = [s for s in samples if s is not None]
    if not valid:
        return None
    if len(valid[0]) == 3:
        images, labels, flows = zip(*valid)
        return torch.stack(images), torch.stack(labels), torch.stack(flows)
    images, labels = zip(*valid)
    return torch.stack(images), torch.stack(labels)


class TaskClips(Dataset):
    """复用现有 Clips，只保留当前专家需要的任务标签。"""

    def __init__(self, entries, task, frames, size, training=False, paired=False,
                 matched=True, speed_jitter=True, windows=1, multiscale_crop=False,
                 domain_augment=False, flow=False, flow_size=224, multi_window=1):
        self.base = Clips(entries, frames, size, training, paired=paired if training else False,
                          matched=matched, speed_jitter=speed_jitter, windows=windows,
                          multiscale_crop=multiscale_crop, domain_augment=domain_augment,
                          return_flow=flow, flow_size=flow_size, multi_window=multi_window)
        self.task_index = TASK_INDEX[task]
        self.flow = flow

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        if sample is None:
            return None
        if self.flow:
            images, targets, flow = sample
            return images, targets[:, self.task_index], flow
        images, targets = sample
        return images, targets[:, self.task_index]


def average_windows(logits, windows):
    if windows == 1:
        return logits
    return logits.unflatten(0, (-1, windows, len(STATES))).mean(1, dtype=torch.float32).flatten(0, 1)


def output_classes(model):
    head = model.head
    return (head[-1] if isinstance(head, nn.Sequential) else head).out_features


def make_loader(entries, args, training=False, windows=1):
    if args.smoke:
        entries = random.Random(42).sample(entries, min(len(entries), SMOKE_SIZE))
    if training and getattr(args, 'time_varying', False):
        data = TimeVaryingClips(entries, args.frames, args.size,
                                flow=getattr(args, 'flow', False),
                                flow_size=getattr(args, 'flow_size', 224),
                                per_frame_crop=getattr(args, 'per_frame_crop', False))
        return DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=collate_time_varying,
                          num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    data = TaskClips(entries, args.task, args.frames, args.size, training,
                     paired=args.paired if training else False, matched=args.matched,
                     speed_jitter=args.speed_jitter, windows=windows,
                     multiscale_crop=args.multiscale_crop,
                     domain_augment=getattr(args, 'domain_augment', False),
                     flow=getattr(args, 'flow', False), flow_size=getattr(args, 'flow_size', 224),
                     multi_window=getattr(args, 'multi_window', 1) if training else 1)
    batch = args.batch if training else max(1, args.batch // (windows * len(STATES)))
    return DataLoader(data, batch_size=batch, shuffle=training, collate_fn=collate,
                      num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)


def run_epoch(model, batches, args, optimizer=None, windows=1):
    training = optimizer is not None
    model.train(training)
    for layer in model.backbone.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    loss_sum = torch.zeros((), device='cuda')
    loss_count = 0
    correct = valid = 0
    predictions, labels = [], []
    total_videos = 0
    with torch.set_grad_enabled(training):
        for batch in batches:
            if batch is None:
                continue
            if len(batch) == 3:
                clips, target, flow = (item.cuda(non_blocking=True) for item in batch)
            else:
                clips, target = (item.cuda(non_blocking=True) for item in batch)
                flow = None
            total_videos += len(target)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                raw = model(clips, flow)
                dense = raw.ndim == 3 and target.ndim == 2
                if raw.ndim == 3 and not dense:
                    raw = raw.mean(1)
                if dense:
                    logits = raw.reshape(-1, raw.size(-1))
                    dense_target = target.reshape(-1)
                    mask = dense_target >= 0
                    loss = (nn.functional.cross_entropy(logits[mask], dense_target[mask])
                            if mask.any() else logits.sum() * 0)
                else:
                    logits = average_windows(raw, windows)
                    mask = target >= 0
                    loss = (nn.functional.cross_entropy(logits[mask], target[mask])
                            if mask.any() else logits.sum() * 0)
                    if training and args.task == 'direction' and getattr(args, 'equivariance_weight', 0) > 0:
                        loss = loss + args.equivariance_weight * reverse_equivariance_loss(logits, target)
                    if training and args.task == 'speed' and getattr(args, 'ordinal_weight', 0) > 0:
                        loss = loss + args.ordinal_weight * speed_ordinal_loss(logits, target)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            count = int(mask.sum().item())
            loss_sum += loss.detach() * count
            loss_count += count
            predicted = logits.argmax(1)
            if dense:
                correct += int((predicted[mask] == dense_target[mask]).sum().item())
                predictions.append(predicted[mask].detach().cpu())
                labels.append(dense_target[mask].cpu())
            else:
                correct += int((predicted[mask] == target[mask]).sum().item())
                predictions.append(predicted.detach().cpu())
                labels.append(target.cpu())
            valid += count
    if not labels:
        raise ValueError('无可用片段，请检查帧率和片段长度')
    predicted, target = torch.cat(predictions), torch.cat(labels)
    n = output_classes(model)
    mask = target >= 0
    confusion = (torch.bincount(target[mask] * n + predicted[mask], minlength=n * n).view(n, n)
                 if mask.any() else torch.zeros((n, n), dtype=torch.long))
    stats = {
        'clips': total_videos,
        'valid_clips': valid,
        'accuracy': round(100 * correct / valid, 2) if valid else None,
        'confusion': confusion.tolist(),
        'windows': windows,
    }
    if loss_count:
        stats['loss'] = round(loss_sum.item() / loss_count, 4)
    views = (1 if training and getattr(args, 'time_varying', False)
             else (2 if training and args.paired else (1 if training else len(STATES))))
    if training and not getattr(args, 'time_varying', False):
        views *= max(1, int(getattr(args, 'multi_window', 1)))
    stats['skipped_videos'] = len(batches.dataset) - total_videos // views
    return stats


def evaluate(path, args, windows, outdir, include_hmdb=True):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = argparse.Namespace(**checkpoint['config'])
    names, _, val_entries, test_entries = ucf_split(config.classes, config.split)
    if names != checkpoint['names']:
        raise ValueError('权重类别顺序与当前数据集不一致')
    datasets = [('val', val_entries), ('test', test_entries)]
    if include_hmdb:
        datasets.append(('hmdb', hmdb_test(names)))
    model = Expert(checkpoint['task'], task_classes(config), config.frames, weights=None,
                   speed_head=config.speed_head,
                   motion_multiscale=getattr(config, 'motion_multiscale', False),
                   head_mlp=getattr(config, 'head_mlp', False),
                   flow=getattr(config, 'flow', False),
                   flow_size=getattr(config, 'flow_size', 224),
                   time_varying=getattr(config, 'time_varying', False))
    model.load_state_dict(checkpoint['model'])
    model.cuda()
    outdir.mkdir(parents=True, exist_ok=True)
    for dataset, entries in datasets:
        stats = run_epoch(model, make_loader(entries, config, windows=windows), config, windows=windows)
        result = {
            'task': checkpoint['task'], 'dataset': dataset, 'epoch': checkpoint['epoch'],
            'config': checkpoint['config'], 'names': names, 'metrics': stats,
        }
        (outdir / f'{dataset}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(f"{checkpoint['task']} {dataset} {windows}w | "
              f"准确率 {stats['accuracy']}% | 有效片段 {stats['valid_clips']}/{stats['clips']} | {outdir / f'{dataset}.json'}",
              flush=True)


def train(args):
    names, train_entries, val_entries, test_entries = ucf_split(args.classes, args.split)
    if args.hmdb_train:
        extra = hmdb_train(names)
        if args.task == 'action':
            extra = [(path, label) for path, label in extra if label >= 0]
        train_entries = train_entries + extra
        print(f"加入 HMDB51 训练集 {len(extra)} 个视频，训练集共 {len(train_entries)} 个", flush=True)
    directory = args.output or Path('runs/experts') / f'{args.task}-{datetime.now():%Y%m%d-%H%M%S}'
    directory.mkdir(parents=True, exist_ok=False)
    model = Expert(args.task, task_classes(args), args.frames, weights=WEIGHTS,
                   speed_head=args.speed_head, motion_multiscale=args.motion_multiscale,
                   head_mlp=args.head_mlp, flow=args.flow, flow_size=args.flow_size,
                   time_varying=args.time_varying).cuda()
    # 与现有实验一致：冻结浅层，只微调 layer3、layer4 和当前专家的任务层。
    model.backbone.requires_grad_(False)
    model.backbone.layer3.requires_grad_(True)
    model.backbone.layer4.requires_grad_(True)
    head = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'name': 'backbone', 'params': backbone, 'lr': args.backbone_lr},
        {'name': 'head', 'params': head, 'lr': args.lr},
    ], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_batches = make_loader(train_entries, args, training=True)
    val_batches = make_loader(val_entries, args)
    path = directory / 'best.pt'
    best = -1
    with SummaryWriter(directory) as writer:
        writer.add_text('config', str(vars(args)))
        for epoch in range(1, args.epochs + 1):
            train_stats = run_epoch(model, train_batches, args, optimizer)
            val_stats = run_epoch(model, val_batches, args)
            writer.add_scalar('train/loss', train_stats['loss'], epoch)
            writer.add_scalar('val/accuracy', val_stats['accuracy'] or 0, epoch)
            for group in optimizer.param_groups:
                writer.add_scalar('lr/' + group['name'], group['lr'], epoch)
            score = val_stats['accuracy'] if val_stats['accuracy'] is not None else -1
            if score > best:
                best = score
                # 配置里只保存基本类型，保证 torch.load(weights_only=True) 可以安全读取。
                config = {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}
                torch.save({'model': model.state_dict(), 'config': config, 'names': names,
                            'task': args.task, 'epoch': epoch, 'train': train_stats,
                            'val': val_stats}, path)
            print(f"{epoch:02}/{args.epochs} | loss {train_stats['loss']:.3f} | "
                  f"验证 {args.task} {val_stats['accuracy']}%", flush=True)
            schedule.step()
    windows = (1, 3) if args.both_windows else (args.windows,)
    for window in windows:
        outdir = directory if window == 1 else directory / 'windows-3'
        evaluate(path, args, window, outdir, include_hmdb=args.hmdb)
    return path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASK_INDEX), required=True)
    parser.add_argument('--classes', type=int, choices=(10, 101), default=101)
    parser.add_argument('--split', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--batch', type=int, default=8, help='每次训练的原视频数')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--lr', type=float, default=1e-3, help='任务头学习率')
    parser.add_argument('--backbone-lr', type=float, default=1e-4)
    parser.add_argument('--paired', choices=('random', 'direction', 'speed'), default=None,
                        help='默认动作/方向用 direction，倍速用 speed')
    parser.add_argument('--matched', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--speed-jitter', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--multiscale-crop', action='store_true')
    parser.add_argument('--domain-augment', action='store_true', help='训练时模拟 HMDB 低分辨率、压缩、模糊和光照变化')
    parser.add_argument('--multi-window', type=int, default=1,
                        help='训练时每个源视频随机抽取的时间窗口数，默认 1')
    parser.add_argument('--hmdb-train', action='store_true', help='加入 HMDB51 split1 训练视频；动作只用可映射类别')
    parser.add_argument('--speed-head', choices=('standard', 'multiscale', 'max-pool', 'multiscale-max'),
                        default='standard')
    parser.add_argument('--motion-multiscale', action='store_true',
                        help='方向/倍速使用 layer3+layer4 多尺度运动编码器')
    parser.add_argument('--head-mlp', action='store_true', help='分类头改为 LayerNorm + 两层 MLP')
    parser.add_argument('--flow', action='store_true', help='倍速专家使用 RGB + 光流双流')
    parser.add_argument('--flow-size', type=int, default=224, help='光流输入分辨率')
    parser.add_argument('--time-varying', action='store_true',
                        help='倍速专家训练使用帧间速度变化片段和逐帧监督')
    parser.add_argument('--per-frame-crop', action='store_true',
                        help='时间变化训练时每帧独立随机裁剪')
    parser.add_argument('--equivariance-weight', type=float, default=0.0,
                        help='方向配对的反序等变损失权重')
    parser.add_argument('--ordinal-weight', type=float, default=0.0,
                        help='倍速配对的有序损失权重')
    parser.add_argument('--smoke', action='store_true', help='每个集合只取少量视频并运行一轮')
    parser.add_argument('--evaluate', type=Path, metavar='BEST_PT')
    parser.add_argument('--windows', type=int, choices=(1, 3), default=1)
    parser.add_argument('--both-windows', action='store_true')
    parser.add_argument('--hmdb', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.paired is None:
        args.paired = 'speed' if args.task == 'speed' else 'direction'
    if args.frames < 8 or args.frames > 32:
        parser.error('--frames 支持 8 到 32')
    if args.batch < 1 or args.size < 1 or args.epochs < 1 or args.workers < 0:
        parser.error('批量、尺寸、轮数应为正数，workers 不能为负')
    if not 1 <= args.multi_window <= 4:
        parser.error('--multi-window 需要在 1 到 4 之间')
    if args.speed_head != 'standard' and args.task != 'speed':
        parser.error('--speed-head 只适用于 speed 专家')
    if args.motion_multiscale and args.task == 'action':
        parser.error('--motion-multiscale 只适用于 direction/speed 专家')
    if args.motion_multiscale and args.speed_head != 'standard':
        parser.error('--motion-multiscale 不能与 --speed-head 同时使用')
    if args.equivariance_weight < 0 or args.ordinal_weight < 0:
        parser.error('辅助损失权重不能为负')
    if args.flow and args.task != 'speed':
        parser.error('--flow 只适用于 speed 专家')
    if args.flow and args.speed_head != 'standard':
        parser.error('--flow 不能与 --speed-head 同时使用')
    if args.flow_size < 32 or args.flow_size > 224:
        parser.error('--flow-size 需要在 32 到 224 之间')
    if args.time_varying and args.task != 'speed':
        parser.error('--time-varying 只适用于 speed 专家')
    if args.time_varying and not args.motion_multiscale:
        parser.error('--time-varying 需要 --motion-multiscale')
    if args.time_varying and args.ordinal_weight:
        parser.error('--time-varying 不能与 --ordinal-weight 同时使用')
    if args.per_frame_crop and not args.time_varying:
        parser.error('--per-frame-crop 需要 --time-varying')
    if args.equivariance_weight and (args.task != 'direction' or args.paired != 'direction'):
        parser.error('--equivariance-weight 需要 direction 专家且 --paired direction')
    if args.ordinal_weight and (args.task != 'speed' or args.paired != 'speed'):
        parser.error('--ordinal-weight 需要 speed 专家且 --paired speed')
    if args.smoke:
        args.epochs = 1
    return args


def main():
    args = arguments()
    if args.evaluate:
        base = args.output or args.evaluate.parent
        for window in ((1, 3) if args.both_windows else (args.windows,)):
            outdir = base if window == 1 else base / 'windows-3'
            evaluate(args.evaluate, args, window, outdir, include_hmdb=args.hmdb)
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，请检查显卡驱动与虚拟机占用。')
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    train(args)


if __name__ == '__main__':
    main()
