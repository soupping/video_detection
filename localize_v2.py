"""MultiTHUMOS 真实视频时序定位 v2。

相对旧版增加：
1. 高召回推理：更低阈值、更小 eval stride，并分别报告 IoU 0.3/0.5；
2. 二阶段验证：训练片段级 verifier 过滤高召回候选；
3. 边界距离回归：额外预测到最近开始/结束边界的帧偏移，用于边界精修。
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from localize import FeatureExtractor, decode_segments, segment_iou
from localize_real import (ACTION_CKPT, ANNOTATIONS, CACHE, INIT_CKPT, VIDEOS,
                           boundary_prf, frame_prf, load_intervals, prepare_features,
                           split_ids)


def nearest_offsets(boundary, radius=24):
    """返回每个帧到最近边界的带符号偏移，以及是否位于边界附近。"""
    boundary = np.asarray(boundary)
    n = len(boundary)
    offset = np.zeros(n, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(boundary > 0.5)
    if len(idx):
        positions = np.arange(n)[:, None]
        dist = idx[None, :] - positions
        choice = np.argmin(np.abs(dist), axis=1)
        delta = dist[np.arange(n), choice].astype(np.float32)
        near = np.abs(delta) <= radius
        offset[near] = delta[near] / float(radius)
        valid[near] = True
    return offset, valid


class WindowDatasetV2(Dataset):
    def __init__(self, ids, cache, window=128, stride=64, soft_boundary=0.0,
                 offset_radius=24):
        self.cache = Path(cache)
        self.window = window
        self.soft_boundary = soft_boundary
        self.offset_radius = offset_radius
        self._loaded = {}
        self.samples = []
        for vid in ids:
            path = self.cache / f'{vid}.pt'
            if not path.exists():
                continue
            data = torch.load(path, map_location='cpu', weights_only=False)
            n = len(data['features'])
            for begin in range(0, max(1, n - window + 1), stride):
                self.samples.append((vid, begin, min(begin + window, n)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        vid, begin, finish = self.samples[index]
        if vid not in self._loaded:
            self._loaded[vid] = torch.load(self.cache / f'{vid}.pt',
                                           map_location='cpu', weights_only=False)
        data = self._loaded[vid]
        x = data['features'][begin:finish].float()
        n = len(x)
        mask = torch.zeros(self.window, dtype=torch.bool)
        mask[:n] = True
        action = torch.zeros(self.window)
        start = torch.zeros(self.window)
        end = torch.zeros(self.window)
        start_offset = torch.zeros(self.window)
        end_offset = torch.zeros(self.window)
        start_valid = torch.zeros(self.window, dtype=torch.bool)
        end_valid = torch.zeros(self.window, dtype=torch.bool)
        action[:n] = torch.from_numpy(np.asarray(data['action'][begin:finish], dtype=np.float32))
        raw_start = np.asarray(data['start'][begin:finish], dtype=np.float32)
        raw_end = np.asarray(data['end'][begin:finish], dtype=np.float32)
        start[:n] = torch.from_numpy(raw_start.copy())
        end[:n] = torch.from_numpy(raw_end.copy())
        so, sv = nearest_offsets(raw_start, self.offset_radius)
        eo, ev = nearest_offsets(raw_end, self.offset_radius)
        start_offset[:n] = torch.from_numpy(so)
        end_offset[:n] = torch.from_numpy(eo)
        start_valid[:n] = torch.from_numpy(sv)
        end_valid[:n] = torch.from_numpy(ev)
        if self.soft_boundary > 0:
            for target in (start, end):
                for i in torch.nonzero(target[:n] > 0.5, as_tuple=False).flatten().tolist():
                    if i > 0:
                        target[i - 1] = max(float(target[i - 1]), self.soft_boundary)
                    if i + 1 < n:
                        target[i + 1] = max(float(target[i + 1]), self.soft_boundary)
        if n < self.window:
            pad = self.window - n
            x = torch.cat([x, x.new_zeros(pad, x.size(1))])
        return (x, action, start, end, start_offset, end_offset,
                start_valid, end_valid, mask)


def collate_v2(samples):
    lengths = [len(s[0]) for s in samples]
    max_len = max(lengths)
    dim = samples[0][0].size(1)
    x = torch.zeros(len(samples), max_len, dim)
    action = torch.zeros(len(samples), max_len)
    start = torch.zeros(len(samples), max_len)
    end = torch.zeros(len(samples), max_len)
    start_offset = torch.zeros(len(samples), max_len)
    end_offset = torch.zeros(len(samples), max_len)
    start_valid = torch.zeros(len(samples), max_len, dtype=torch.bool)
    end_valid = torch.zeros(len(samples), max_len, dtype=torch.bool)
    mask = torch.zeros(len(samples), max_len, dtype=torch.bool)
    for i, sample in enumerate(samples):
        xi, ai, si, ei, so, eo, sv, ev, mi = sample
        n = len(xi)
        x[i, :n] = xi
        action[i, :n] = ai
        start[i, :n] = si
        end[i, :n] = ei
        start_offset[i, :n] = so
        end_offset[i, :n] = eo
        start_valid[i, :n] = sv
        end_valid[i, :n] = ev
        mask[i, :n] = mi
    return x, action, start, end, start_offset, end_offset, start_valid, end_valid, mask


class LocalizerV2(nn.Module):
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
        self.start_offset = nn.Linear(out, 1)
        self.end_offset = nn.Linear(out, 1)

    def forward(self, x):
        h = self.proj(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        h, _ = self.gru(h)
        return torch.cat([
            self.action(h), self.start(h), self.end(h),
            self.start_offset(h), self.end_offset(h),
        ], dim=-1)


def sequence_loss_v2(logits, action, start, end, start_offset, end_offset,
                     start_valid, end_valid, mask, boundary_weight=2.0,
                     boundary_pos_weight=10.0, offset_weight=1.0):
    a, s, e = logits[..., 0], logits[..., 1], logits[..., 2]
    so, eo = logits[..., 3], logits[..., 4]

    def bce(pred, target, pos_weight=1.0):
        weight = torch.where(target > 0.5, pos_weight, 1.0)
        return (F.binary_cross_entropy_with_logits(pred, target, reduction='none')
                * weight * mask).sum() / mask.sum()

    def offset_loss(pred, target, valid):
        active = valid & mask
        if active.sum() == 0:
            return pred.new_zeros(())
        value = F.smooth_l1_loss(pred, target, reduction='none', beta=0.1)
        return (value * active).sum() / active.sum()

    return (bce(a, action, 1.0)
            + boundary_weight * bce(s, start, boundary_pos_weight)
            + boundary_weight * bce(e, end, boundary_pos_weight)
            + offset_weight * (offset_loss(so, start_offset, start_valid)
                               + offset_loss(eo, end_offset, end_valid)))


def decode_clean(prob, threshold=0.3, min_len=2, gap=0):
    segments = decode_segments(prob, threshold, min_len)
    if gap:
        merged = []
        for begin, end in segments:
            if merged and begin - merged[-1][1] - 1 <= gap:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((begin, end))
        segments = merged
    return segments


def refine_segments(segments, start_offset, end_offset, radius=24):
    n = len(start_offset)
    refined = []
    for begin, end in segments:
        lo, hi = max(0, begin - radius), min(n - 1, begin + radius)
        b = lo + int(np.argmin(np.abs(start_offset[lo:hi + 1])))
        lo, hi = max(0, end - radius), min(n - 1, end + radius)
        e = lo + int(np.argmin(np.abs(end_offset[lo:hi + 1])))
        if e <= b:
            b, e = begin, end
        refined.append((int(b), int(e)))
    return refined


def segment_prf_v2(preds, truths, threshold=0.3, min_len=2, gap=0,
                   use_offset=False, iou_threshold=0.5):
    tp = fp = fn = 0
    for vid in preds:
        ps = decode_clean(preds[vid][:, 0], threshold, min_len, gap)
        if use_offset:
            ps = refine_segments(ps, preds[vid][:, 3], preds[vid][:, 4])
        ts = decode_segments(truths[vid][0], 0.5, 2)
        pairs = []
        for i, t in enumerate(ts):
            for j, p in enumerate(ps):
                iou = segment_iou(t, p)
                if iou >= iou_threshold:
                    pairs.append((iou, i, j))
        pairs.sort(reverse=True)
        used_t, used_p = set(), set()
        for _, i, j in pairs:
            if i not in used_t and j not in used_p:
                used_t.add(i)
                used_p.add(j)
                tp += 1
        fn += len(ts) - len(used_t)
        fp += len(ps) - len(used_p)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return round(100 * precision, 2), round(100 * recall, 2)


def stitch_predictions_v2(model, ids, cache, window, stride, device='cuda', batch=32):
    model.eval()
    predictions, truth = {}, {}
    with torch.inference_mode():
        for vid in ids:
            path = Path(cache) / f'{vid}.pt'
            if not path.exists():
                continue
            data = torch.load(path, map_location='cpu', weights_only=False)
            features = data['features'].float()
            n = len(features)
            acc = torch.zeros(n, 5)
            count = torch.zeros(n, 1)
            begins = list(range(0, max(1, n - window + 1), stride))
            for start in range(0, len(begins), batch):
                chunks, spans = [], []
                for begin in begins[start:start + batch]:
                    end = min(begin + window, n)
                    chunk = torch.zeros(window, features.size(1))
                    chunk[:end - begin] = features[begin:end]
                    chunks.append(chunk)
                    spans.append((begin, end))
                probs = model(torch.stack(chunks).to(device)).float().sigmoid().cpu()
                for p, (begin, end) in zip(probs, spans):
                    acc[begin:end] += p[:end - begin]
                    count[begin:end] += 1
            predictions[vid] = (acc / count).numpy()
            truth[vid] = (data['action'], data['start'], data['end'])
    return predictions, truth


def evaluate_full_v2(model, ids, cache, args, use_offset=False):
    preds, truth = stitch_predictions_v2(model, ids, cache, args.window,
                                          args.eval_stride)
    fp, fr, ff = frame_prf(preds, truth)
    bp, br, bf = boundary_prf(preds, truth, 0.2, 2, 2)
    p3, r3 = segment_prf_v2(preds, truth, 0.3, 2, 0, use_offset, 0.3)
    p5, r5 = segment_prf_v2(preds, truth, 0.3, 2, 0, use_offset, 0.5)
    return {'frame_precision': fp, 'frame_recall': fr, 'frame_f1': ff,
            'boundary_precision': bp, 'boundary_recall': br, 'boundary_f1': bf,
            'segment_precision_03': p3, 'segment_recall_03': r3,
            'segment_precision_05': p5, 'segment_recall_05': r5}


def tune_postprocess(preds, truths, use_offset=False):
    best = None
    high_recall = None
    for threshold in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
        for min_len in (1, 2, 4, 8):
            for gap in (0, 2, 4, 8):
                p3, r3 = segment_prf_v2(preds, truths, threshold, min_len, gap,
                                        use_offset, 0.3)
                f3 = 2 * p3 * r3 / max(1e-9, p3 + r3)
                if best is None or (f3, r3) > best[0]:
                    best = ((f3, r3), threshold, min_len, gap)
                if high_recall is None or (r3, p3) > high_recall[0]:
                    high_recall = ((r3, p3), threshold, min_len, gap)
    return {'segment_threshold': best[1], 'segment_min_len': best[2],
            'segment_gap': best[3], 'segment_iou': 0.3,
            'high_recall_threshold': high_recall[1],
            'high_recall_min_len': high_recall[2],
            'high_recall_gap': high_recall[3]}


def evaluate_with_postprocess(preds, truths, tune, use_offset=False):
    p3, r3 = segment_prf_v2(preds, truths, tune['segment_threshold'],
                            tune['segment_min_len'], tune['segment_gap'],
                            use_offset, 0.3)
    p5, r5 = segment_prf_v2(preds, truths, tune['segment_threshold'],
                            tune['segment_min_len'], tune['segment_gap'],
                            use_offset, 0.5)
    hp, hr = segment_prf_v2(preds, truths, tune['high_recall_threshold'],
                            tune['high_recall_min_len'], tune['high_recall_gap'],
                            use_offset, 0.3)
    return {'segment_precision_03': p3, 'segment_recall_03': r3,
            'segment_precision_05': p5, 'segment_recall_05': r5,
            'high_recall_precision_03': hp, 'high_recall_recall_03': hr}


class SegmentVerifier(nn.Module):
    def __init__(self, dim=2048, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _pool_with_cumsum(cumsum, begin, end):
    return (cumsum[end + 1] - cumsum[begin]) / float(end - begin + 1)


def build_verifier_data(ids, cache, intervals, seed=42, max_each=5000):
    rng = random.Random(seed)
    ids = list(ids)
    rng.shuffle(ids)
    positives, negatives = [], []
    for vid in ids:
        if len(positives) >= max_each and len(negatives) >= max_each:
            break
        path = Path(cache) / f'{vid}.pt'
        if not path.exists():
            continue
        data = torch.load(path, map_location='cpu', weights_only=False)
        features = data['features'].float()
        n = len(features)
        if n < 4:
            continue
        times = np.asarray(data['times'])
        cumsum = torch.cat([torch.zeros(1, features.size(1)), features.cumsum(0)], 0)
        true = []
        for begin, finish in intervals.get(vid, []):
            s = int(np.searchsorted(times, begin, 'left'))
            e = int(np.searchsorted(times, finish, 'right') - 1)
            s = max(0, min(n - 1, s))
            e = max(s, min(n - 1, e))
            if e - s + 1 >= 2:
                true.append((s, e))
        if not true:
            continue
        for s, e in true:
            if len(positives) < max_each:
                positives.append(_pool_with_cumsum(cumsum, s, e))
        for s, e in true:
            if len(negatives) >= max_each:
                break
            length = e - s + 1
            for _ in range(2):
                for _try in range(20):
                    length2 = max(2, int(length * rng.uniform(0.7, 1.3)))
                    ns = rng.randrange(0, max(1, n - length2 + 1))
                    ne = min(n - 1, ns + length2 - 1)
                    if all(segment_iou((ns, ne), (a, b)) < 0.1 for a, b in true):
                        negatives.append(_pool_with_cumsum(cumsum, ns, ne))
                        break
    if not positives or not negatives:
        raise ValueError('verifier 训练样本不足')
    x = torch.stack(positives + negatives)
    y = torch.cat([torch.ones(len(positives)), torch.zeros(len(negatives))])
    return x, y


def train_verifier(model, x, y, epochs=8, batch=64, lr=1e-3, device='cuda'):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(x)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb = x[idx].to(device), y[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        print(f'verifier {epoch}/{epochs} loss {total / n:.4f}', flush=True)
    return model


def _feature_dict(ids, cache):
    out = {}
    for vid in ids:
        path = Path(cache) / f'{vid}.pt'
        if path.exists():
            data = torch.load(path, map_location='cpu', weights_only=False)
            out[vid] = data['features'].float()
    return out


def evaluate_two_stage(preds, truths, features, verifier, tune,
                       threshold=0.5, use_offset=False):
    model = verifier.cuda().eval()
    tp = fp = fn = 0
    for vid in preds:
        ps = decode_clean(preds[vid][:, 0], tune['high_recall_threshold'],
                          tune['high_recall_min_len'], tune['high_recall_gap'])
        if use_offset:
            ps = refine_segments(ps, preds[vid][:, 3], preds[vid][:, 4])
        kept = []
        with torch.inference_mode():
            for s, e in ps:
                feat = features[vid][s:e + 1].mean(0).cuda()
                score = torch.sigmoid(model(feat.unsqueeze(0))).item()
                if score >= threshold:
                    kept.append((s, e))
        ts = decode_segments(truths[vid][0], 0.5, 2)
        pairs = []
        for i, t in enumerate(ts):
            for j, p in enumerate(kept):
                iou = segment_iou(t, p)
                if iou >= 0.3:
                    pairs.append((iou, i, j))
        pairs.sort(reverse=True)
        used_t, used_p = set(), set()
        for _, i, j in pairs:
            if i not in used_t and j not in used_p:
                used_t.add(i); used_p.add(j); tp += 1
        fn += len(ts) - len(used_t)
        fp += len(kept) - len(used_p)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return round(100 * precision, 2), round(100 * recall, 2)


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    intervals = load_intervals()
    complete = lambda v: ((VIDEOS / f'{v}.mp4').exists()
                          and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists())
    validation = sorted(v for v in intervals if v.startswith('video_validation_') and complete(v))
    test = sorted(v for v in intervals if v.startswith('video_test_') and complete(v))
    train_ids, val_ids = split_ids(validation, args.n_val)
    if args.limit_train:
        train_ids = train_ids[:args.limit_train]
    if args.limit_val:
        val_ids = val_ids[:args.limit_val]
    if args.limit_test:
        test = test[:args.limit_test]
    print(f'训练 {len(train_ids)} 段 | 验证 {len(val_ids)} 段 | 泛化测试 {len(test)} 段', flush=True)
    if len(train_ids) < 4 or len(val_ids) < 2:
        raise SystemExit('完整视频不足，无法划分训练/验证集')
    extractor = FeatureExtractor(args.action_ckpt, args.size).cuda().eval()
    prepare_features(train_ids + val_ids + test, extractor, args)
    del extractor
    torch.cuda.empty_cache()

    cache = Path(args.cache_dir)
    train_data = WindowDatasetV2(train_ids, cache, args.window, args.stride,
                                 args.boundary_soft, args.offset_radius)
    print(f'窗口数：训练 {len(train_data)}，验证视频 {len(val_ids)}，测试视频 {len(test)}', flush=True)
    if not len(train_data):
        raise SystemExit('没有可用训练窗口')
    directory = args.output or Path('runs/localization') / f'multithumos-v2-{datetime.now():%Y%m%d-%H%M%S}'
    directory.mkdir(parents=True, exist_ok=False)
    model = LocalizerV2(args.dim).cuda()
    if args.init and Path(args.init).exists():
        ckpt = torch.load(args.init, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
        print(f'续训起点：{args.init} (epoch {ckpt.get("epoch")}) missing={len(missing)}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                        collate_fn=collate_v2, num_workers=0)
    path = directory / 'best.pt'
    best = -1.0
    with SummaryWriter(directory) as writer:
        writer.add_text('config', str(vars(args)))
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            batches = 0
            for batch in loader:
                x, action, start, end, so, eo, sv, ev, mask = (t.cuda() for t in batch)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = sequence_loss_v2(logits.float(), action, start, end,
                                            so, eo, sv, ev, mask,
                                            args.boundary_weight,
                                            args.boundary_pos_weight,
                                            args.offset_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.detach())
                batches += 1
            train_loss = total_loss / max(1, batches)
            val = evaluate_full_v2(model, val_ids, cache, args, args.use_offset)
            score = val['frame_f1'] + val['boundary_f1'] + 2 * val['segment_recall_03']
            writer.add_scalar('train/loss', train_loss, epoch)
            for key in ('frame_f1', 'boundary_f1', 'segment_recall_03',
                        'segment_precision_03', 'segment_recall_05'):
                writer.add_scalar(f'val/{key}', val[key], epoch)
            if score > best:
                best = score
                config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                torch.save({'model': model.state_dict(), 'config': config,
                            'epoch': epoch, 'val': val}, path)
            print(f'{epoch:02}/{args.epochs} | loss {train_loss:.4f} | '
                  f'val frameF1 {val["frame_f1"]}% | boundaryF1 {val["boundary_f1"]}% | '
                  f'segP03 {val["segment_precision_03"]}% segR03 {val["segment_recall_03"]}%', flush=True)
            schedule.step()
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'])
    val_pred, val_truth = stitch_predictions_v2(model, val_ids, cache, args.window,
                                                 args.eval_stride)
    test_pred, test_truth = stitch_predictions_v2(model, test, cache, args.window,
                                                  args.eval_stride)
    tune = tune_postprocess(val_pred, val_truth, args.use_offset)
    results = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               'train_videos': len(train_ids), 'val_videos': len(val_ids),
               'test_videos': len(test), 'epoch': ckpt['epoch'],
               'postprocess': tune}
    for name, preds, truth in [('val', val_pred, val_truth), ('test', test_pred, test_truth)]:
        fp, fr, ff = frame_prf(preds, truth)
        bp, br, bf = boundary_prf(preds, truth, 0.2, 2, 2)
        metrics = evaluate_with_postprocess(preds, truth, tune, args.use_offset)
        results[name] = {'frame_precision': fp, 'frame_recall': fr, 'frame_f1': ff,
                         'boundary_precision': bp, 'boundary_recall': br, 'boundary_f1': bf,
                         **metrics}
        print(f'{name} | {results[name]}', flush=True)
    if args.two_stage:
        vx, vy = build_verifier_data(train_ids, cache, intervals)
        verifier = SegmentVerifier(args.dim, args.verifier_hidden)
        verifier = train_verifier(verifier, vx, vy, args.verifier_epochs,
                                  device='cuda')
        torch.save({'model': verifier.state_dict()}, directory / 'verifier.pt')
        val_features = _feature_dict(val_ids, cache)
        test_features = _feature_dict(test, cache)
        vp, vr = evaluate_two_stage(val_pred, val_truth, val_features, verifier, tune,
                                    args.verifier_threshold, args.use_offset)
        tp, tr = evaluate_two_stage(test_pred, test_truth, test_features, verifier, tune,
                                    args.verifier_threshold, args.use_offset)
        results['two_stage'] = {'threshold': args.verifier_threshold,
                                'val_precision_03': vp, 'val_recall_03': vr,
                                'test_precision_03': tp, 'test_recall_03': tr}
        print(f'two_stage | {results["two_stage"]}', flush=True)
    (directory / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{directory}/best.pt', flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--target-fps', type=int, default=12)
    p.add_argument('--window', type=int, default=128)
    p.add_argument('--stride', type=int, default=64)
    p.add_argument('--eval-stride', type=int, default=16)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--dim', type=int, default=2048)
    p.add_argument('--boundary-weight', type=float, default=2.0)
    p.add_argument('--boundary-pos-weight', type=float, default=10.0)
    p.add_argument('--boundary-soft', type=float, default=0.5)
    p.add_argument('--offset-radius', type=int, default=24)
    p.add_argument('--offset-weight', type=float, default=1.0)
    p.add_argument('--use-offset', action='store_true', help='推理时用边界偏移精修')
    p.add_argument('--two-stage', action='store_true', help='训练并使用片段级 verifier')
    p.add_argument('--verifier-epochs', type=int, default=8)
    p.add_argument('--verifier-hidden', type=int, default=256)
    p.add_argument('--verifier-threshold', type=float, default=0.5)
    p.add_argument('--n-val', type=int, default=40)
    p.add_argument('--limit-train', type=int)
    p.add_argument('--limit-val', type=int)
    p.add_argument('--limit-test', type=int)
    p.add_argument('--init', type=Path, default=INIT_CKPT)
    p.add_argument('--action-ckpt', type=Path, default=ACTION_CKPT,
                   help='逐帧特征使用的动作专家权重')
    p.add_argument('--cache-dir', type=Path, default=CACHE)
    p.add_argument('--refresh-features', action='store_true')
    p.add_argument('--output', type=Path)
    return p.parse_args()


def main():
    args = arguments()
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    train(args)


if __name__ == '__main__':
    main()
