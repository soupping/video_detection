"""低成本时序定位：逐帧特征合成训练动作性/边界时序头。

流程：
1. 用现有动作专家骨干（关闭 TSM 的帧间位移）提取逐帧 2048 维特征；
2. 从 UCF101 训练/验证/测试视频和 HMDB51 测试视频合成带任意边界的特征序列；
3. 训练轻量 1D-Conv + BiGRU 头，输出动作性、开始、结束概率；
4. 评估帧级动作性、边界 F1 和片段召回。
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from clips import hmdb_test, ucf_split
from experts import Expert, task_classes
from network import TemporalShift

CACHE = Path('runs/localization/features')


class FeatureExtractor(nn.Module):
    """动作专家骨干的逐帧空间特征提取器，关闭 TSM 以支持任意长序列。"""

    def __init__(self, checkpoint, size=224):
        super().__init__()
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
        config = argparse.Namespace(**ckpt['config'])
        self.model = Expert('action', task_classes(config), config.frames, weights=None,
                            head_mlp=getattr(config, 'head_mlp', False))
        self.model.load_state_dict(ckpt['model'])
        self.backbone = self.model.backbone
        for module in self.backbone.modules():
            if isinstance(module, TemporalShift):
                module.enabled = False
        self.backbone.eval()
        self.register_buffer('mean', torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))
        self.size = size

    @torch.inference_mode()
    def forward(self, frames):
        # frames: [T, 3, H, W] uint8 / float -> [T, 2048]
        x = (frames.float() - self.mean) / self.std
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return self.backbone.avgpool(x).flatten(1)


def read_frames(path, size=224, target_fps=12, max_frames=32):
    """按目标帧率均匀抽取最多 max_frames 帧；返回 [T,3,H,W] float32。"""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            return None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if count <= 0:
            return None
        n = max(4, min(max_frames, int(round(count / fps * target_fps))))
        indices = np.unique(np.floor(np.linspace(0, count - 1, n)).astype(int))
        wanted = set(indices.tolist())
        frames, images = [], []
        pos = 0
        while len(images) < len(indices):
            ok, image = cap.read()
            if not ok:
                break
            if pos in wanted:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                images.append(torch.from_numpy(image).permute(2, 0, 1))
            pos += 1
        if not images:
            return None
        return torch.stack(images)
    finally:
        cap.release()


def extract_bank(entries, extractor, args, name):
    """提取并缓存一组视频的逐帧特征。"""
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'{name}.pt'
    if path.exists() and not args.refresh_features:
        return torch.load(path, map_location='cpu', weights_only=False)
    bank = []
    skipped = 0
    for i, (video, _) in enumerate(entries, 1):
        frames = read_frames(video, args.size, args.target_fps, args.max_frames)
        if frames is None:
            skipped += 1
            continue
        chunks = []
        for start in range(0, len(frames), 16):
            chunk = frames[start:start + 16].cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feature = extractor(chunk)
            chunks.append(feature.float().cpu().half())
        bank.append(torch.cat(chunks))
        if i % 100 == 0:
            print(f'特征提取 {name}: {i}/{len(entries)}，成功 {len(bank)}，跳过 {skipped}', flush=True)
    torch.save(bank, path)
    print(f'特征缓存 {name}: {len(bank)} 段，跳过 {skipped}，保存到 {path}', flush=True)
    return bank


class SyntheticSequences(Dataset):
    """从逐帧特征池在线合成带动作区间和任意边界的序列。"""

    def __init__(self, bank, length=4000, seed=42):
        self.bank = bank
        self.length = length
        self.seed = seed

    def __len__(self):
        return self.length

    def _background(self, rng, n, mean):
        mode = rng.randrange(3)
        if mode == 0:
            base = torch.zeros_like(mean)
        elif mode == 1:
            source = self.bank[rng.randrange(len(self.bank))]
            base = source[rng.randrange(len(source))].float()
        else:
            source = self.bank[rng.randrange(len(self.bank))]
            base = source.float().mean(0)
        return (base[None] + torch.randn(n, base.numel()) * 0.08).half()

    def __getitem__(self, index):
        rng = random.Random(self.seed + index)
        features = self.bank
        mean = features[0][0].float()
        pieces, action, start, end = [], [], [], []
        if rng.random() < 0.5:
            gap = rng.randint(2, 10)
            pieces.append(self._background(rng, gap, mean))
            action.extend([0] * gap); start.extend([0] * gap); end.extend([0] * gap)
        n_segments = rng.randint(1, 3)
        for seg in range(n_segments):
            if seg:
                gap = rng.randint(3, 16)
                pieces.append(self._background(rng, gap, mean))
                action.extend([0] * gap); start.extend([0] * gap); end.extend([0] * gap)
            source = features[rng.randrange(len(features))]
            seg_len = rng.randint(8, min(28, len(source)))
            offset = rng.randint(0, len(source) - seg_len)
            piece = source[offset:offset + seg_len]
            pieces.append(piece)
            action.extend([1] * seg_len)
            start.extend([0] * seg_len); start[-seg_len] = 1
            end.extend([0] * seg_len); end[-1] = 1
            if sum(len(p) for p in pieces) > 110:
                break
        if rng.random() < 0.5:
            gap = rng.randint(2, 10)
            pieces.append(self._background(rng, gap, mean))
            action.extend([0] * gap); start.extend([0] * gap); end.extend([0] * gap)
        x = torch.cat(pieces, 0).float()
        return x, torch.tensor(action, dtype=torch.float32), \
            torch.tensor(start, dtype=torch.float32), torch.tensor(end, dtype=torch.float32)


def collate_sequences(samples):
    lengths = [len(s[0]) for s in samples]
    max_len = max(lengths)
    dim = samples[0][0].size(1)
    x = torch.zeros(len(samples), max_len, dim)
    action = torch.zeros(len(samples), max_len)
    start = torch.zeros(len(samples), max_len)
    end = torch.zeros(len(samples), max_len)
    mask = torch.zeros(len(samples), max_len, dtype=torch.bool)
    for i, sample in enumerate(samples):
        if len(sample) == 5:
            xi, ai, si, ei, mi = sample
        else:
            xi, ai, si, ei = sample
            mi = torch.ones(len(xi), dtype=torch.bool)
        n = len(xi)
        x[i, :n], action[i, :n], start[i, :n], end[i, :n] = xi, ai, si, ei
        mask[i, :n] = mi.bool()
    return x, action, start, end, mask


class TemporalLocalizer(nn.Module):
    """动作性 + 开始/结束边界的轻量时序头。"""

    def __init__(self, dim=2048, width=256, hidden=128):
        super().__init__()
        self.proj = nn.Linear(dim, width)
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, width), nn.GELU(),
        )
        self.gru = nn.GRU(width, hidden, batch_first=True, bidirectional=True)
        out = hidden * 2
        self.action = nn.Linear(out, 1)
        self.start = nn.Linear(out, 1)
        self.end = nn.Linear(out, 1)

    def forward(self, x):
        # x: [B,T,2048] -> [B,T,3]
        h = self.proj(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        h, _ = self.gru(h)
        return torch.cat([self.action(h), self.start(h), self.end(h)], dim=-1)


def sequence_loss(logits, action, start, end, mask, boundary_weight=2.0, boundary_pos_weight=4.0):
    a, s, e = logits[..., 0], logits[..., 1], logits[..., 2]
    def bce(pred, target, pos_weight=1.0):
        weight = torch.where(target > 0.5, pos_weight, 1.0)
        return (nn.functional.binary_cross_entropy_with_logits(
            pred, target, reduction='none') * weight * mask).sum() / mask.sum()
    return (bce(a, action, 1.0) + boundary_weight * bce(s, start, boundary_pos_weight)
            + boundary_weight * bce(e, end, boundary_pos_weight))


def decode_segments(action_prob, threshold=0.5, min_len=2):
    active = action_prob > threshold
    segments, start = [], None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(active) - 1):
            end = i if flag else i - 1
            if end - start + 1 >= min_len:
                segments.append((start, end))
            start = None
    return segments


def boundary_counts(pred, true, tol=2):
    """边界点匹配：预测边界与真实边界距离不超过 tol 帧算命中。"""
    pred = np.flatnonzero(pred > 0.5)
    true = np.flatnonzero(true > 0.5)
    used = set()
    tp = 0
    for p in pred:
        for j, t in enumerate(true):
            if j not in used and abs(int(p) - int(t)) <= tol:
                used.add(j); tp += 1; break
    return tp, len(pred) - tp, len(true) - tp


def segment_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = max(a[1], b[1]) - min(a[0], b[0]) + 1
    return inter / union if union else 0.0


def evaluate_sequences(model, loader, device='cuda'):
    model.eval()
    action_correct = action_total = 0
    tp = fp = fn = 0
    seg_tp = seg_fp = seg_fn = 0
    b_tp = b_fp = b_fn = 0
    with torch.inference_mode():
        for x, action, start, end, mask in loader:
            logits = model(x.to(device))
            probs = logits.float().sigmoid().cpu()
            pred_a = (probs[..., 0] > 0.5) & mask
            true_a = (action > 0.5) & mask
            action_correct += int((pred_a[mask] == true_a[mask]).sum())
            action_total += int(mask.sum())
            tp += int((pred_a & true_a).sum()); fp += int((pred_a & ~true_a).sum()); fn += int((~pred_a & true_a).sum())
            for i in range(len(x)):
                n = int(mask[i].sum())
                for boundary, target in ((probs[i, :n, 1], start[i, :n]),
                                         (probs[i, :n, 2], end[i, :n])):
                    bt, bf, bn = boundary_counts(boundary.numpy(), target.numpy())
                    b_tp += bt; b_fp += bf; b_fn += bn
                pred_segs = decode_segments(probs[i, :n, 0].numpy())
                true_segs = decode_segments(action[i, :n].numpy(), threshold=0.5, min_len=2)
                used = set()
                for ts in true_segs:
                    hit = False
                    for j, ps in enumerate(pred_segs):
                        if j not in used and segment_iou(ts, ps) >= 0.5:
                            used.add(j); hit = True; break
                    if hit: seg_tp += 1
                    else: seg_fn += 1
                seg_fp += len(pred_segs) - len(used)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    b_precision = b_tp / max(1, b_tp + b_fp)
    b_recall = b_tp / max(1, b_tp + b_fn)
    return {
        'frame_accuracy': round(100 * action_correct / max(1, action_total), 2),
        'frame_f1': round(100 * 2 * precision * recall / max(1e-9, precision + recall), 2),
        'boundary_f1': round(100 * 2 * b_precision * b_recall / max(1e-9, b_precision + b_recall), 2),
        'segment_precision': round(100 * seg_tp / max(1, seg_tp + seg_fp), 2),
        'segment_recall': round(100 * seg_tp / max(1, seg_tp + seg_fn), 2),
        'segments_true': seg_tp + seg_fn,
        'segments_pred': seg_tp + seg_fp,
    }


def train(args):
    names, train_entries, val_entries, test_entries = ucf_split(101, 1)
    hmdb_entries = hmdb_test(names)
    rng = random.Random(42)
    subsets = {
        'train': rng.sample(train_entries, min(args.max_train, len(train_entries))),
        'val': rng.sample(val_entries, min(args.max_val, len(val_entries))),
        'test': rng.sample(test_entries, min(args.max_test, len(test_entries))),
        'hmdb': rng.sample(hmdb_entries, min(args.max_hmdb, len(hmdb_entries))),
    }
    extractor = FeatureExtractor(args.action_checkpoint, args.size).cuda().eval()
    banks = {name: extract_bank(entries, extractor, args, name) for name, entries in subsets.items()}
    del extractor
    torch.cuda.empty_cache()
    directory = args.output or Path('runs/localization') / f'localizer-{datetime.now():%Y%m%d-%H%M%S}'
    directory.mkdir(parents=True, exist_ok=False)
    device = 'cuda'
    model = TemporalLocalizer(banks['train'][0].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_data = SyntheticSequences(banks['train'], args.sequences, seed=42)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                              collate_fn=collate_sequences, num_workers=0)
    val_data = SyntheticSequences(banks['val'], args.val_sequences, seed=142)
    val_loader = DataLoader(val_data, batch_size=args.batch, shuffle=False,
                            collate_fn=collate_sequences, num_workers=0)
    path = directory / 'best.pt'
    best = -1.0
    with SummaryWriter(directory) as writer:
        writer.add_text('config', str(vars(args)))
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0; batches = 0
            for x, action, start, end, mask in train_loader:
                x, action, start, end, mask = (t.to(device) for t in (x, action, start, end, mask))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = sequence_loss(logits.float(), action, start, end, mask)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.detach()); batches += 1
            train_loss = total_loss / max(1, batches)
            val = evaluate_sequences(model, val_loader, device)
            writer.add_scalar('train/loss', train_loss, epoch)
            writer.add_scalar('val/frame_f1', val['frame_f1'], epoch)
            writer.add_scalar('val/boundary_f1', val['boundary_f1'], epoch)
            writer.add_scalar('val/segment_recall', val['segment_recall'], epoch)
            score = val['frame_f1'] + val['segment_recall']
            if score > best:
                best = score
                config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                torch.save({'model': model.state_dict(), 'config': config,
                            'epoch': epoch, 'val': val}, path)
            print(f'{epoch:02}/{args.epochs} | loss {train_loss:.4f} | '
                  f'val frameF1 {val["frame_f1"]}% | segR {val["segment_recall"]}%', flush=True)
            schedule.step()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    results = {'config': config, 'epoch': torch.load(path, map_location='cpu', weights_only=True)['epoch'],
               'val': evaluate_sequences(model, val_loader, device)}
    for name in ('test', 'hmdb'):
        loader = DataLoader(SyntheticSequences(banks[name], args.val_sequences, seed=242),
                            batch_size=args.batch, shuffle=False, collate_fn=collate_sequences)
        results[name] = evaluate_sequences(model, loader, device)
        print(f'{name} | {results[name]}', flush=True)
    (directory / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{directory}/best.pt', flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action-checkpoint', type=Path,
                        default=Path('runs/experts/full-20261219-154014/action/best.pt'))
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--target-fps', type=int, default=12)
    parser.add_argument('--max-frames', type=int, default=32)
    parser.add_argument('--max-train', type=int, default=800)
    parser.add_argument('--max-val', type=int, default=200)
    parser.add_argument('--max-test', type=int, default=200)
    parser.add_argument('--max-hmdb', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--sequences', type=int, default=4000)
    parser.add_argument('--val-sequences', type=int, default=400)
    parser.add_argument('--refresh-features', action='store_true')
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    train(args)


if __name__ == '__main__':
    main()
