"""MultiTHUMOS 65 类多标签动作专家微调。

保留原 UCF101 动作专家权重，新建独立 checkpoint：
- 从原动作专家加载 ResNet-50 + TSM 骨干；
- 用 MultiTHUMOS 真实动作区间训练 65 类 sigmoid 多标签分类头；
- 区间外扩 0.5 秒并加入背景负样本，适应候选区间边界误差；
- 按类别均衡采样，保存验证集指标和每类阈值。
"""

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from experts import Expert
from localize_real import split_ids, VIDEOS, load_intervals
from localize_v3 import load_class_intervals

CACHE = Path('runs/experts/action-mt-cache')
OLD_ACTION = Path('runs/experts/full-20261219-154014/action/best.pt')


def complete_videos(ids):
    return [v for v in ids if (VIDEOS / f'{v}.mp4').exists()
            and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists()]


def labels_for_clip(gt_video, start, end, classes):
    labels = np.zeros(classes, dtype=np.float32)
    clip_len = max(1e-3, end - start)
    for cid, s, e in gt_video:
        overlap = max(0.0, min(end, e) - max(start, s))
        if overlap >= max(0.2, 0.3 * min(e - s, clip_len)):
            labels[cid] = 1.0
    return labels


def select_clips(names, gt, train_ids, val_ids, args):
    rng = random.Random(args.seed)
    classes = len(names)

    def build(ids, per_class, neg_count, split):
        by_class = defaultdict(list)
        for vid in ids:
            for cid, s, e in gt.get(vid, []):
                if e - s >= 0.2:
                    by_class[cid].append((vid, s, e))
        selected, seen = [], set()
        for cid in range(classes):
            items = by_class.get(cid, [])
            rng.shuffle(items)
            for vid, s, e in items[:per_class]:
                start = max(0.0, s - args.margin)
                end = e + args.margin
                key = (vid, round(start, 2), round(end, 2))
                if key in seen:
                    continue
                seen.add(key)
                selected.append({
                    'vid': vid, 'start': start, 'end': end, 'split': split,
                    'labels': labels_for_clip(gt.get(vid, []), start, end, classes),
                })
        # 背景负样本：与所有标注区间重叠都小于 0.2 秒。
        negatives = 0
        attempts = 0
        while negatives < neg_count and attempts < neg_count * 50:
            attempts += 1
            vid = rng.choice(ids)
            intervals = gt.get(vid, [])
            if not intervals:
                continue
            duration = max(e for _, _, e in intervals) + 5.0
            start = rng.uniform(0, max(1.0, duration - 1.0))
            end = min(duration, start + rng.uniform(1.0, 5.0))
            if end <= start:
                continue
            if any(max(0.0, min(end, e) - max(start, s)) > 0.2 for _, s, e in intervals):
                continue
            key = (vid, round(start, 2), round(end, 2))
            if key in seen:
                continue
            seen.add(key)
            selected.append({
                'vid': vid, 'start': start, 'end': end, 'split': split,
                'labels': np.zeros(classes, dtype=np.float32),
            })
            negatives += 1
        return selected

    return (build(train_ids, args.per_class, args.negatives, 'train'),
            build(val_ids, args.val_per_class, args.val_negatives, 'val'))


def extract_split(clips, directory, args):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = len(clips)
    shape = (n, args.frames, args.size, args.size, 3)
    array = np.memmap(directory / 'clips.u8', dtype=np.uint8, mode='w+', shape=shape)
    labels = np.stack([c['labels'] for c in clips]).astype(np.float32)
    np.save(directory / 'labels.npy', labels)
    groups = defaultdict(list)
    for idx, clip in enumerate(clips):
        groups[clip['vid']].append((idx, clip))
    for gi, (vid, items) in enumerate(groups.items(), 1):
        path = VIDEOS / f'{vid}.mp4'
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not cap.isOpened():
            print(f'打开失败 {vid}', flush=True)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            cap.release()
            continue
        needed = defaultdict(list)
        for idx, clip in items:
            times = np.linspace(clip['start'], clip['end'], args.frames)
            indices = np.clip(np.floor(times * fps).astype(int), 0, count - 1)
            for slot, frame in enumerate(indices):
                needed[int(frame)].append((idx, slot))
        last = max(needed)
        pos = 0
        while pos <= last:
            if not cap.grab():
                break
            if pos in needed:
                ok, image = cap.retrieve()
                if ok:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = cv2.resize(image, (args.size, args.size), interpolation=cv2.INTER_AREA)
                    for idx, slot in needed[pos]:
                        array[idx, slot] = image
            pos += 1
        cap.release()
        if gi % 5 == 0 or gi == len(groups):
            print(f'缓存 {directory.name} {gi}/{len(groups)}: {vid}', flush=True)
    array.flush()
    meta = [{k: c[k] for k in ('vid', 'start', 'end', 'split')} for c in clips]
    (directory / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n')
    return directory


class ClipDataset(Dataset):
    def __init__(self, directory, frames, size, training=False):
        self.directory = Path(directory)
        meta = json.loads((self.directory / 'meta.json').read_text())
        self.labels = torch.from_numpy(np.load(self.directory / 'labels.npy'))
        self.array = np.memmap(self.directory / 'clips.u8', dtype=np.uint8, mode='r',
                               shape=(len(meta), frames, size, size, 3))
        self.training = training

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        frames = torch.from_numpy(np.array(self.array[index])).permute(0, 3, 1, 2)
        return frames, self.labels[index]


def build_model(names, args):
    model = Expert('action', len(names), frames=args.frames, weights=None, head_mlp=False)
    old = torch.load(args.init_action, map_location='cpu', weights_only=True)
    backbone = {k: v for k, v in old['model'].items()
                if k.startswith('backbone.') or k in ('mean', 'std')}
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    bad = [k for k in missing if not k.startswith('head.')]
    if bad:
        raise ValueError(f'骨干权重不匹配：{bad[:5]}')
    return model


def average_precision(y, scores):
    # y, scores: [N, C]
    aps = []
    for c in range(y.shape[1]):
        if y[:, c].sum() == 0:
            continue
        order = np.argsort(-scores[:, c])
        yc = y[order, c]
        tp = np.cumsum(yc)
        precision = tp / np.arange(1, len(yc) + 1)
        recall = tp / max(1.0, yc.sum())
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
        aps.append(ap)
    return 100.0 * float(np.mean(aps)) if aps else 0.0


def evaluate(model, loader, names):
    model.eval()
    probs, ys = [], []
    with torch.inference_mode():
        for frames, labels in loader:
            x = frames.cuda(non_blocking=True).float()
            x = (x - model.mean) / model.std
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            probs.append(logits.float().sigmoid().cpu())
            ys.append(labels)
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    positive = y.sum(1) > 0
    top = {}
    for k in (1, 3, 5):
        idx = np.argsort(-p, axis=1)[:, :k]
        hits = np.take_along_axis(y, idx, axis=1).max(1) > 0
        top[f'top{k}'] = round(100.0 * float(hits[positive].mean()) if positive.any() else 0.0, 2)
    return {
        'top1': top['top1'], 'top3': top['top3'], 'top5': top['top5'],
        'map': round(average_precision(y, p), 2),
        'positive_clips': int(positive.sum()), 'negative_clips': int((~positive).sum()),
    }


def calibrate_thresholds(model, loader):
    model.eval()
    probs, ys = [], []
    with torch.inference_mode():
        for frames, labels in loader:
            x = (frames.cuda(non_blocking=True).float() - model.mean) / model.std
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            probs.append(logits.float().sigmoid().cpu())
            ys.append(labels)
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    thresholds = {}
    for c in range(y.shape[1]):
        best = (0.5, -1.0)
        if y[:, c].sum() == 0:
            thresholds[c] = 0.5
            continue
        for t in np.arange(0.1, 0.91, 0.05):
            pred = p[:, c] >= t
            tp = float((pred & (y[:, c] > 0.5)).sum())
            fp = float((pred & (y[:, c] <= 0.5)).sum())
            fn = float((~pred & (y[:, c] > 0.5)).sum())
            f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
            if f1 > best[1]:
                best = (round(float(t), 2), f1)
        thresholds[c] = best[0]
    return thresholds


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    names, gt = load_class_intervals()
    validation = complete_videos(sorted(v for v in gt if v.startswith('video_validation_')))
    train_ids, val_ids = split_ids(validation, args.n_val)
    if args.smoke:
        train_ids, val_ids = train_ids[:8], val_ids[:4]
    print(f'MultiTHUMOS 动作专家：训练 {len(train_ids)} 段 | 验证 {len(val_ids)} 段 | 类别 {len(names)}', flush=True)
    train_clips, val_clips = select_clips(names, gt, train_ids, val_ids, args)
    if args.smoke:
        train_clips, val_clips = train_clips[:80], val_clips[:40]
    print(f'训练片段 {len(train_clips)} | 验证片段 {len(val_clips)}', flush=True)
    cache = Path(args.cache)
    train_dir = cache / 'train'
    val_dir = cache / 'val'
    if args.refresh_cache or not (train_dir / 'clips.u8').exists():
        extract_split(train_clips, train_dir, args)
    if args.refresh_cache or not (val_dir / 'clips.u8').exists():
        extract_split(val_clips, val_dir, args)

    train_data = ClipDataset(train_dir, args.frames, args.size, training=True)
    val_data = ClipDataset(val_dir, args.frames, args.size, training=False)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False,
                            num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    model = build_model(names, args).cuda()
    model.backbone.requires_grad_(False)
    model.backbone.layer3.requires_grad_(True)
    model.backbone.layer4.requires_grad_(True)
    head = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'name': 'backbone', 'params': backbone, 'lr': args.backbone_lr},
        {'name': 'head', 'params': head, 'lr': args.lr},
    ], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    y = train_data.labels.numpy()
    pos = y.sum(0)
    neg = len(y) - pos
    pw = torch.from_numpy(np.clip(neg / np.maximum(pos, 1), 1.0, 20.0).astype(np.float32)).cuda()
    directory = args.output or Path('runs/experts') / f'action-mt-{args.seed}'
    directory.mkdir(parents=True, exist_ok=True)
    best_path = directory / 'best.pt'
    best = -1.0
    with SummaryWriter(directory) as writer:
        writer.add_text('config', str(vars(args)))
        for epoch in range(1, args.epochs + 1):
            model.train()
            for layer in model.backbone.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
            total = 0.0
            steps = 0
            for frames, labels in train_loader:
                x = frames.cuda(non_blocking=True).float()
                target = labels.cuda(non_blocking=True)
                if True:
                    flip = torch.rand(x.size(0), device=x.device) < 0.5
                    x[flip] = x[flip].flip(-1)
                    scale = torch.empty(x.size(0), 1, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
                    shift = torch.empty(x.size(0), 1, 1, 1, 1, device=x.device).uniform_(-8, 8)
                    x = x * scale + shift
                x = (x - model.mean) / model.std
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += float(loss.detach()) * len(x)
                steps += len(x)
            val = evaluate(model, val_loader, names)
            writer.add_scalar('train/loss', total / max(1, steps), epoch)
            for k, v in val.items():
                writer.add_scalar('val/' + k, v, epoch)
            score = val['map'] + val['top5']
            if score > best:
                best = score
                thresholds = calibrate_thresholds(model, val_loader)
                torch.save({
                    'model': model.state_dict(),
                    'config': {'task': 'action', 'classes': len(names), 'frames': args.frames,
                               'size': args.size, 'head_mlp': False, 'multi_label': True},
                    'names': names, 'task': 'action', 'epoch': epoch,
                    'val': val, 'thresholds': thresholds,
                }, best_path)
            print(f"{epoch:02}/{args.epochs} | loss {total / max(1, steps):.4f} | "
                  f"val top1 {val['top1']} top3 {val['top3']} top5 {val['top5']} mAP {val['map']}", flush=True)
            schedule.step()
    print(f'完成动作专家微调：{best_path}', flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-action', type=Path, default=OLD_ACTION)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--output', type=Path)
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--backbone-lr', type=float, default=5e-5)
    p.add_argument('--per-class', type=int, default=40)
    p.add_argument('--val-per-class', type=int, default=15)
    p.add_argument('--negatives', type=int, default=500)
    p.add_argument('--val-negatives', type=int, default=150)
    p.add_argument('--margin', type=float, default=0.5)
    p.add_argument('--n-val', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--refresh-cache', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.smoke:
        args.epochs = 1
    return args


if __name__ == '__main__':
    train(arguments())
