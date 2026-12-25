"""pixi run train [--classes 101]；pixi run evaluate runs/.../best.pt [--hmdb]。"""

import argparse
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from clips import PAIRS, Clips, STATES, collate, hmdb_test, ucf_split
from metrics import TASKS, report, summarize
from network import STAGES, VideoModel

DEFAULT_BATCH = 8


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classes', type=int, choices=(10, 101), default=10)
    p.add_argument('--split', type=int, choices=(1, 2, 3), default=1)
    p.add_argument('--arch', choices=('mean', 'tsm', *STAGES), default='tsm-conv')
    p.add_argument('--paired', nargs='?', choices=PAIRS, const='direction', default=False,
                   help='同源双样本：随机不同状态、同速反向或同向变速')
    p.add_argument('--rank-weight', type=float, default=0.0, help='同源变换排序损失权重')
    p.add_argument('--frames', type=int, choices=(8, 16), default=8)
    p.add_argument('--matched', action='store_true', help='8/16 帧消融共用可用视频、时间中心和有效性检查')
    p.add_argument('--speed-jitter', action='store_true', help='训练时在三档倍速内随机扰动采样间隔')
    p.add_argument('--multiscale-crop', action='store_true', help='训练时同源各帧共享随机裁剪尺度')
    p.add_argument('--speed-head', choices=('standard', 'multiscale', 'max-pool', 'multiscale-max'), default='standard',
                   help='absolute 模型的速度分支：原版、1/2/4 帧差分或空间最大池化')
    p.add_argument('--windows', type=int, choices=(1, 3), default=1, help='独立评估时平均各窗口的 logits')
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=DEFAULT_BATCH, help='每次训练的原视频数，配对时每段生成两个样本')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3, help='分类头学习率')
    p.add_argument('--backbone-lr', type=float, default=1e-4)
    p.add_argument('--direction-weight', type=float, default=0.5)
    p.add_argument('--speed-weight', type=float, default=0.5)
    p.add_argument('--smoke', action='store_true', help='每个集合只取少量视频，运行一轮')
    p.add_argument('--evaluate', type=Path, metavar='BEST_PT')
    p.add_argument('--hmdb', action='store_true', help='训练结束后追加 HMDB51 外测；配合 --evaluate 则只跑外测')
    args = p.parse_args()
    if min(args.batch, args.size, args.epochs) < 1 or args.workers < 0:
        p.error('尺寸、批量、轮数应为正数，workers 不能为负')
    if args.windows != 1 and not args.evaluate:
        p.error('--windows 3 仅用于 --evaluate 已训练权重')
    if args.rank_weight < 0 or (args.rank_weight and args.paired not in ('speed', 'direction')):
        p.error('排序权重须非负，启用时须选择 --paired speed 或 --paired direction')
    if args.smoke:
        args.epochs = 1
    return args


def loader(items, args, training=False, windows=1):
    if args.smoke:
        items = random.Random(42).sample(items, min(len(items), 12))
    clips = Clips(items, args.frames, args.size, training, paired=training and args.paired,
                  matched=getattr(args, 'matched', False), speed_jitter=getattr(args, 'speed_jitter', False),
                  windows=windows, multiscale_crop=getattr(args, 'multiscale_crop', False))
    batch = args.batch if training else max(1, args.batch // (windows * len(STATES)))
    return DataLoader(clips, batch_size=batch, shuffle=training, collate_fn=collate,
                      num_workers=args.workers, pin_memory=True,
                      persistent_workers=args.workers > 0)


def pair_rank_loss(logits, labels):
    # TransRank 式双向间隔：每种变换在自身片段上的分数应高于同伴上的同类分数。
    scores = logits.float().unflatten(0, (-1, 2))
    classes = labels.view(-1, 2, 1)
    own = scores.gather(2, classes)
    other = scores.gather(2, classes.flip(1)).flip(1)
    return (1 + other - own).relu().mean()


def average_windows(logits, windows):
    # 按视频、窗口、六个播放状态分组。同一状态的窗口合并后只计一次预测。
    grouped = logits.unflatten(0, (-1, windows, len(STATES)))
    return grouped.mean(1, dtype=torch.float32).flatten(0, 1)


def run_epoch(model, batches, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    # 小批量微调保留预训练的 BN 统计量。
    for layer in model.backbone.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    weights = (1.0, args.direction_weight, args.speed_weight)
    predictions, labels = [], []
    loss_sums = torch.zeros(3, device='cuda')
    rank_task = TASKS.index(args.paired) if training and args.rank_weight else None
    rank_sum = torch.zeros((), device='cuda') if rank_task is not None else None
    counts = torch.zeros(3, device='cuda', dtype=torch.long)
    with torch.set_grad_enabled(training):
        for batch in batches:
            if batch is None:
                continue
            clips, target = (t.cuda(non_blocking=True) for t in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(clips)
                if batches.dataset.windows > 1:
                    outputs = tuple(average_windows(y, batches.dataset.windows) for y in outputs)
                losses = torch.stack([
                    nn.functional.cross_entropy(y, target[:, i], reduction='sum', ignore_index=-1)
                    for i, y in enumerate(outputs)
                ])
            loss_sums += losses.detach()
            counts += (target >= 0).sum(0)
            if training:
                loss = sum(w * value for w, value in zip(weights, losses)) / len(target)
                if rank_task is not None:
                    rank = pair_rank_loss(outputs[rank_task], target[:, rank_task])
                    loss = loss + args.rank_weight * rank
                    rank_sum += rank.detach() * len(target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            predictions.append(torch.stack([y.argmax(1) for y in outputs], 1))
            labels.append(target)
    if not labels:
        raise ValueError('无可用片段，请检查帧率和片段长度')
    truth = torch.cat(labels).cpu()
    predicted = torch.cat(predictions).cpu()
    stats = summarize(predicted, truth, args.classes)
    views = (2 if batches.dataset.paired else 1) if training else len(STATES)
    stats['skipped_videos'] = len(batches.dataset) - len(truth) // views
    averages = (loss_sums / counts.clamp_min(1)).tolist()
    for name, value, count in zip(TASKS, averages, counts.tolist()):
        if count:
            stats[name + '_loss'] = value
    if stats['mapped_clips'] == len(truth):
        stats['loss'] = sum(w * value for w, value in zip(weights, averages))
    if rank_task is not None:
        stats['rank_loss'] = rank_sum.item() / len(truth)
        stats['loss'] += args.rank_weight * stats['rank_loss']
    if not training:
        # 每个视频依次是正放三档、倒放三档。配对指标不改变单片段推理。
        direction = predicted[:, 1].view(-1, 2, 3)
        both = (direction[:, 0] == 0) & (direction[:, 1] == 1)
        stats['direction_both'] = round(100 * both.float().mean().item(), 2)
        normal = stats['speed_confusion'][1]
        stats['speed_1x_recall'] = round(100 * normal[1] / sum(normal), 2)
    return stats


def log_metrics(writer, group, stats, epoch):
    for key, value in stats.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f'{key}/{group}', value, epoch)
    writer.flush()


def validation_mean(stats):
    return sum(stats[k] for k in TASKS) / len(TASKS)


def training_model(args, names):
    source = getattr(args, 'init_from', None)
    if not source:
        return VideoModel(args.classes, args.frames, args.arch, speed_head=args.speed_head)
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    if checkpoint['names'] != names:
        raise ValueError('微调起点与训练集类别顺序不一致')
    model = VideoModel(args.classes, args.frames, args.arch, weights=None, speed_head=args.speed_head)
    state = checkpoint['model']
    if args.speed_head in ('multiscale', 'multiscale-max'):
        # 保留间隔 1 的分类权重和原偏置，新增间隔 2、4 的列从零开始训练。
        weight = state['speed.weight']
        state['speed.weight'] = nn.functional.pad(weight, (0, 2 * weight.size(1)))
    model.load_state_dict(state, strict=True)
    return model


def make_optimizer(model, args):
    # 冻结浅层，只微调最后两个残差阶段和新分类头。
    model.backbone.requires_grad_(False)
    model.backbone.layer3.requires_grad_(True)
    model.backbone.layer4.requires_grad_(True)
    groups = {'backbone': args.backbone_lr}
    if getattr(args, 'init_from', None):
        groups.update(action=args.lr, direction=args.direction_lr, speed=args.speed_lr)
    else:
        groups['head'] = args.lr
    params = {name: [] for name in groups}
    for name, param in model.named_parameters():
        if param.requires_grad:
            branch = name.split('.', 1)[0].removesuffix('_encoder')
            params[branch if branch in groups else 'head'].append(param)
    return torch.optim.AdamW([{'name': name, 'params': params[name], 'lr': lr}
                              for name, lr in groups.items()], weight_decay=1e-4)


def fit(args, names, train, val, directory, writer):
    model = training_model(args, names).cuda()
    optimizer = make_optimizer(model, args)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_batches, val_batches = loader(train, args, True), loader(val, args)
    best = -1
    path = directory / 'best.pt'
    writer.add_text('config', str(vars(args)))
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_batches, args, optimizer)
        val_stats = run_epoch(model, val_batches, args)
        log_metrics(writer, 'train', train_stats, epoch)
        log_metrics(writer, 'val', val_stats, epoch)
        for group in optimizer.param_groups:
            writer.add_scalar('lr/' + group['name'], group['lr'], epoch)
        schedule.step()
        # 三个任务等权选择模型，绝不根据测试集选轮次。
        score = validation_mean(val_stats)
        writer.add_scalar('val_mean/val', score, epoch)
        if score > best:
            best = score
            torch.save({'model': model.state_dict(), 'config': vars(args), 'names': names,
                        'train': train_stats, 'val': val_stats, 'epoch': epoch}, path)
        print(f"{epoch:02}/{args.epochs} | loss {train_stats['loss']:.3f} | 验证 (%) "
              f"动作 {val_stats['action']}  方向 {val_stats['direction']}  速度 {val_stats['speed']}", flush=True)
    return path


def evaluate(path, external, writer, windows=1):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    args = argparse.Namespace(**checkpoint['config'])
    names = checkpoint['names']
    if external:
        test = hmdb_test(names)
    else:
        current, _, _, test = ucf_split(args.classes, args.split)
        if names != current:
            raise ValueError('权重类别与本地类别顺序不同')
    model = VideoModel(args.classes, args.frames, args.arch, weights=None,
                       speed_head=getattr(args, 'speed_head', 'standard'))
    model.load_state_dict(checkpoint.pop('model'))
    stats = run_epoch(model.cuda(), loader(test, args, windows=windows), args)
    stats['windows'] = windows
    group = 'hmdb' if external else 'test'
    log_metrics(writer, group, stats, checkpoint['epoch'])
    report(Path(writer.log_dir) / (group + '.json'), writer, checkpoint, stats, external)


def run(args, directory=None):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，请检查 nvidia-smi 与显卡直通状态。')
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    if args.evaluate:
        output = directory or args.evaluate.parent
        if directory is None and args.windows > 1:
            output = output / f'windows-{args.windows}'
        with SummaryWriter(output) as writer:
            evaluate(args.evaluate, args.hmdb, writer, args.windows)
        return
    names, train, val, _ = ucf_split(args.classes, args.split)
    tag = 'smoke' if args.smoke else f'ucf{args.classes}'
    directory = directory or Path('runs') / f'{tag}-{args.arch}-{datetime.now():%Y%m%d-%H%M%S}'
    directory.mkdir(parents=True, exist_ok=False)
    with SummaryWriter(directory) as writer:
        path = fit(args, names, train, val, directory, writer)
        evaluate(path, False, writer)
        if args.hmdb:
            evaluate(path, True, writer)


if __name__ == '__main__':
    run(arguments())
