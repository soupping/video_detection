"""MultiTHUMOS 时序动作检测 v4：逐帧 65 类时序头 + 多尺度滑窗 + 融合。

A. 逐帧 65 类时序头：在 12 FPS 缓存特征上训练 1D 卷积头，输出每帧 65 类概率；
B. 多尺度滑窗：2/4/8/16 秒窗口、0.5 秒步长，输出 65 类多标签概率并回填到帧；
C. 融合：在验证集上选择 A/B 权重和阈值，再在测试集评估。
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from localize import segment_iou
from localize_real import CACHE, VIDEOS, split_ids
from localize_v3 import class_names, load_class_intervals, match_events

FPS = 12
SCALES = (24, 48, 96, 192)  # 2/4/8/16 秒
STRIDE = 6  # 0.5 秒


def load_video(vid):
    data = torch.load(Path(CACHE) / f'{vid}.pt', map_location='cpu', weights_only=False)
    return data['features'].half(), np.asarray(data['times'], dtype=np.float32)


def intervals_frames(times, intervals):
    out = []
    for cid, start, end in intervals:
        s = int(np.searchsorted(times, start, 'left'))
        e = int(np.searchsorted(times, end, 'right') - 1)
        if e >= s and s < len(times):
            out.append((cid, s, min(e, len(times) - 1), start, end))
    return out


def dense_labels(times, intervals, classes=65):
    labels = np.zeros((len(times), classes), dtype=np.uint8)
    for cid, s, e, _, _ in intervals_frames(times, intervals):
        labels[s:e + 1, cid] = 1
    return labels


def complete_ids(ids):
    return [v for v in ids if (Path(CACHE) / f'{v}.pt').exists()]


def dense_chunks(features, labels, chunk=256, stride=128):
    n = len(features)
    chunks = []
    for begin in range(0, max(1, n - chunk + 1), stride):
        end = min(begin + chunk, n)
        chunks.append((features[begin:end], labels[begin:end]))
    return chunks


class DenseTemporalHead(nn.Module):
    def __init__(self, dim=2048, hidden=256, classes=65):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2),
        )
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden, hidden, 5, padding=2 * d, dilation=d)
            for d in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.GroupNorm(8, hidden) for _ in range(4)])
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        # x: [B, T, D]
        h = self.input(x).transpose(1, 2)
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.gelu(norm(conv(h)))
        return self.head(h.transpose(1, 2))


class WindowClassifier(nn.Module):
    def __init__(self, dim=2048, hidden=512, classes=65):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(hidden // 2, classes),
        )

    def forward(self, x):
        return self.net(x)


def pos_weight(labels):
    # labels: [N, C] 0/1 numpy
    pos = labels.sum(0).astype(np.float32)
    neg = len(labels) - pos
    w = np.divide(neg, np.maximum(pos, 1.0))
    return torch.from_numpy(np.clip(w, 1.0, 20.0).astype(np.float32))


def train_dense(train_ids, val_ids, store, names, args):
    model = DenseTemporalHead(args.dim, args.hidden, len(names)).cuda()
    # 训练集标签统计，计算类别权重。
    counts = np.zeros(len(names), dtype=np.float64)
    total = 0
    for vid in train_ids:
        labels = store[vid][1]
        counts += labels.sum(0)
        total += len(labels)
    pos = np.maximum(counts, 1)
    neg = np.maximum(total - counts, 1)
    pw = torch.from_numpy(np.clip(neg / pos, 1.0, 20.0).astype(np.float32)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.dense_lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.dense_epochs)
    best = -1.0
    best_path = Path(args.output) / 'dense_best.pt'
    for epoch in range(1, args.dense_epochs + 1):
        model.train()
        rng = random.Random(args.seed + epoch)
        order = train_ids[:]
        rng.shuffle(order)
        total_loss = 0.0
        steps = 0
        for vid in order:
            features, labels = store[vid]
            chunks = dense_chunks(features, labels, args.chunk, args.chunk // 2)
            for i in range(0, len(chunks), args.batch):
                batch = chunks[i:i + args.batch]
                x = torch.stack([torch.from_numpy(np.asarray(c[0], dtype=np.float32)) for c in batch]).cuda()
                y = torch.stack([torch.from_numpy(np.asarray(c[1], dtype=np.float32)) for c in batch]).cuda()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.detach())
                steps += 1
        schedule.step()
        print(f'dense {epoch}/{args.dense_epochs} loss {total_loss / max(1, steps):.4f}', flush=True)
        if epoch == args.dense_epochs or epoch % max(1, args.dense_epochs // 4) == 0:
            val = evaluate_method(model, 'dense', val_ids, store, names, args, threshold=args.threshold)
            print(f'  dense val P {val["precision"]} R {val["recall"]} F1 {val["f1"]} '
                  f'err {val["boundary_error_seconds"].get("mean")}s', flush=True)
            if val['f1'] > best:
                best = val['f1']
                torch.save({'model': model.state_dict(), 'epoch': epoch, 'val': val}, best_path)
    if not best_path.exists():
        torch.save({'model': model.state_dict(), 'epoch': args.dense_epochs}, best_path)
    ckpt = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'])
    return model, ckpt


def predict_dense(model, vid, store, batch_frames=65536):
    model.eval()
    features, _ = store[vid]
    x = torch.from_numpy(np.asarray(features, dtype=np.float32)).cuda()
    out = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(x), batch_frames):
            out.append(model(x[i:i + batch_frames].unsqueeze(0)).float().sigmoid().cpu())
    return torch.cat(out, 1).squeeze(0).numpy()


def build_window_data(train_ids, store, names, args):
    xs, ys = [], []
    rng = random.Random(args.seed)
    all_windows = []
    for vid in train_ids:
        features, labels = store[vid]
        n = len(features)
        times = store.times[vid]
        truth = store.intervals[vid]
        # cumsum 只在当前视频上计算，float32 足够。
        cumsum = np.cumsum(np.asarray(features, dtype=np.float32), axis=0)
        cumsum = np.concatenate([np.zeros((1, cumsum.shape[1]), dtype=np.float32), cumsum], 0)
        for scale in args.scales:
            if n < scale:
                continue
            for begin in range(0, n - scale + 1, args.stride):
                end = begin + scale
                # 窗口均值特征。
                mean = (cumsum[end] - cumsum[begin]) / float(scale)
                y = np.zeros(len(names), dtype=np.float32)
                for cid, ts, te, _, _ in truth:
                    ov = max(0, min(end - 1, te) - max(begin, ts) + 1)
                    if ov <= 0:
                        continue
                    # 动作与窗口有充分重叠，且窗口不能几乎全是背景。
                    if ov >= 0.5 * min(scale, te - ts + 1) and ov >= 0.25 * scale:
                        y[cid] = 1.0
                all_windows.append((mean.astype(np.float16), y))
    if not all_windows:
        raise ValueError('没有滑窗训练样本')
    # 控制内存：均匀采样，保持所有尺度覆盖。
    if len(all_windows) > args.max_windows:
        all_windows = rng.sample(all_windows, args.max_windows)
    xs = np.stack([w[0] for w in all_windows]).astype(np.float16)
    ys = np.stack([w[1] for w in all_windows]).astype(np.float16)
    print(f'滑窗样本 {len(xs)} | 正样本 {int((ys.sum(1) > 0).sum())} | '
          f'负样本 {int((ys.sum(1) == 0).sum())}', flush=True)
    return torch.from_numpy(xs), torch.from_numpy(ys)


def train_window(x, y, names, args):
    model = WindowClassifier(args.dim, args.window_hidden, len(names)).cuda()
    pw = pos_weight(y.numpy()).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.window_lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.window_epochs)
    loader = DataLoader(TensorDataset(x, y), batch_size=args.window_batch, shuffle=True,
                        num_workers=0, pin_memory=True)
    for epoch in range(1, args.window_epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for xb, yb in loader:
            xb = xb.float().cuda()
            yb = yb.float().cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits.float(), yb, pos_weight=pw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(xb)
            steps += len(xb)
        schedule.step()
        print(f'window {epoch}/{args.window_epochs} loss {total / max(1, steps):.4f}', flush=True)
    return model


def predict_window(model, vid, store, args, batch=4096):
    model.eval()
    features, _ = store[vid]
    n = len(features)
    cumsum = np.cumsum(np.asarray(features, dtype=np.float32), axis=0)
    cumsum = np.concatenate([np.zeros((1, cumsum.shape[1]), dtype=np.float32), cumsum], 0)
    acc = np.zeros((n, len(store.names)), dtype=np.float32)
    cnt = np.zeros(n, dtype=np.float32)
    for scale in args.scales:
        if n < scale:
            continue
        begins = list(range(0, n - scale + 1, args.stride))
        if not begins:
            continue
        feats = np.stack([(cumsum[b + scale] - cumsum[b]) / float(scale) for b in begins])
        probs = []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(feats), batch):
                xb = torch.from_numpy(feats[i:i + batch].astype(np.float32)).cuda()
                probs.append(model(xb).float().sigmoid().cpu().numpy())
        probs = np.concatenate(probs, 0)
        # 每个窗口的概率回填到窗口覆盖的帧，按覆盖次数平均。
        diff = np.zeros((n + 1, len(store.names)), dtype=np.float32)
        diff_cnt = np.zeros(n + 1, dtype=np.float32)
        for b, p in zip(begins, probs):
            e = b + scale
            diff[b] += p
            diff[e] -= p
            diff_cnt[b] += 1
            diff_cnt[e] -= 1
        acc += np.cumsum(diff, axis=0)[:n]
        cnt += np.cumsum(diff_cnt)[:n]
    return acc / np.maximum(cnt[:, None], 1.0)


def decode_events(probs, times, threshold=0.3, min_len=6, gap=6, smooth=5):
    """逐类阈值解码，合并相邻区间，输出事件列表。"""
    events = []
    if len(probs) == 0:
        return events
    # 简单时间平滑，减少逐帧抖动。
    if smooth > 1:
        kernel = np.ones(smooth, dtype=np.float32) / smooth
        padded = np.pad(probs, ((smooth // 2, smooth // 2), (0, 0)), mode='edge')
        probs = np.stack([np.convolve(padded[:, c], kernel, mode='valid')[:len(probs)]
                          for c in range(probs.shape[1])], 1)
    for cid in range(probs.shape[1]):
        mask = probs[:, cid] >= threshold
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        runs = []
        s = prev = int(idx[0])
        for i in idx[1:]:
            i = int(i)
            if i <= prev + gap + 1:
                prev = i
            else:
                runs.append((s, prev))
                s = prev = i
        runs.append((s, prev))
        for s, e in runs:
            if e - s + 1 < min_len:
                continue
            events.append({
                'class_id': cid,
                'start': float(times[s]),
                'end': float(times[e]),
                'score': float(probs[s:e + 1, cid].mean()),
            })
    return events


def evaluate_probs(probs_by_vid, store, names, args, threshold=0.3):
    total_tp = total_fp = total_fn = 0
    errors, start_errors, end_errors = [], [], []
    for vid, probs in probs_by_vid.items():
        times = store.times[vid]
        truth = store.intervals[vid]
        events = decode_events(probs, times, threshold, args.min_len, args.gap)
        tp, fp, fn, pairs = match_events(events, truth, args.iou)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        for p, t, iou in pairs:
            se = abs(p['start'] - t[3])
            ee = abs(p['end'] - t[4])
            start_errors.append(se)
            end_errors.append(ee)
            errors.append((se + ee) / 2)
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    def stats(values):
        if not values:
            return {}
        arr = np.asarray(values)
        return {'mean': round(float(arr.mean()), 3), 'median': round(float(np.median(arr)), 3),
                'p75': round(float(np.percentile(arr, 75)), 3),
                'p90': round(float(np.percentile(arr, 90)), 3),
                'within_1s': round(100 * float((arr <= 1).mean()), 2),
                'within_2s': round(100 * float((arr <= 2).mean()), 2),
                'max': round(float(arr.max()), 3)}
    return {
        'videos': len(probs_by_vid), 'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
        'precision': round(100 * precision, 2), 'recall': round(100 * recall, 2),
        'f1': round(100 * f1, 2),
        'matched_segments': len(errors),
        'boundary_error_seconds': stats(errors),
        'start_error_seconds': stats(start_errors),
        'end_error_seconds': stats(end_errors),
    }


def evaluate_method(model, kind, ids, store, names, args, threshold=0.3):
    probs = {}
    for vid in ids:
        probs[vid] = predict_dense(model, vid, store) if kind == 'dense' else predict_window(model, vid, store, args)
    return evaluate_probs(probs, store, names, args, threshold)


class Store:
    def __init__(self, names, gt):
        self.names = names
        self.gt = gt
        self.cache = {}
        self.times = {}
        self.intervals = {}
        self.labels = {}

    def __getitem__(self, vid):
        if vid not in self.cache:
            features, times = load_video(vid)
            intervals = intervals_frames(times, self.gt.get(vid, []))
            labels = dense_labels(times, self.gt.get(vid, []), len(self.names))
            self.cache[vid] = (features, labels)
            self.times[vid] = times
            self.intervals[vid] = intervals
            self.labels[vid] = labels
        return self.cache[vid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=12, help='逐帧头训练轮数')
    parser.add_argument('--dense-epochs', type=int, default=None)
    parser.add_argument('--window-epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--window-batch', type=int, default=512)
    parser.add_argument('--chunk', type=int, default=256)
    parser.add_argument('--dense-lr', type=float, default=3e-4)
    parser.add_argument('--window-lr', type=float, default=1e-3)
    parser.add_argument('--dim', type=int, default=2048)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--window-hidden', type=int, default=512)
    parser.add_argument('--scales', type=int, nargs='+', default=list(SCALES))
    parser.add_argument('--stride', type=int, default=STRIDE)
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--iou', type=float, default=0.3)
    parser.add_argument('--min-len', type=int, default=6)
    parser.add_argument('--gap', type=int, default=6)
    parser.add_argument('--max-windows', type=int, default=150000)
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-val', type=int)
    parser.add_argument('--limit-test', type=int)
    parser.add_argument('--skip-dense', action='store_true')
    parser.add_argument('--skip-window', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.dense_epochs is None:
        args.dense_epochs = args.epochs
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    names, gt = load_class_intervals()
    val_all = sorted(v for v in gt if v.startswith('video_validation_'))
    test_all = sorted(v for v in gt if v.startswith('video_test_'))
    val_all = complete_ids(val_all)
    test_all = complete_ids(test_all)
    train_ids, val_ids = split_ids(val_all, 40)
    if args.limit_train:
        train_ids = train_ids[:args.limit_train]
    if args.limit_val:
        val_ids = val_ids[:args.limit_val]
    if args.limit_test:
        test_all = test_all[:args.limit_test]
    print(f'训练 {len(train_ids)} 段 | 验证 {len(val_ids)} 段 | 测试 {len(test_all)} 段', flush=True)
    store = Store(names, gt)
    out = args.output or Path('runs/localization') / f'localize-v4-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir(parents=True, exist_ok=True)
    args.output = out

    dense_model = window_model = None
    if not args.skip_dense:
        dense_model, dense_ckpt = train_dense(train_ids, val_ids, store, names, args)
    if not args.skip_window:
        x, y = build_window_data(train_ids, store, names, args)
        window_model = train_window(x, y, names, args)
        torch.save({'model': window_model.state_dict(), 'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, out / 'window.pt')
        del x, y
        torch.cuda.empty_cache()

    # 生成验证集和测试集的逐帧概率。
    def make_probs(ids):
        d = w = None
        if dense_model is not None:
            d = {vid: predict_dense(dense_model, vid, store) for vid in ids}
        if window_model is not None:
            w = {vid: predict_window(window_model, vid, store, args) for vid in ids}
        return d, w

    val_d, val_w = make_probs(val_ids)
    test_d, test_w = make_probs(test_all)

    def combined(d, w, alpha):
        if d is None:
            return w
        if w is None:
            return d
        return {vid: alpha * d[vid] + (1 - alpha) * w[vid] for vid in d}

    # 在验证集上选择融合权重和阈值。
    best = None
    grid = [0.0, 0.25, 0.5, 0.75, 1.0] if (val_d is not None and val_w is not None) else [1.0 if val_d is not None else 0.0]
    thresholds = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
    for alpha in grid:
        pv = combined(val_d, val_w, alpha)
        for threshold in thresholds:
            res = evaluate_probs(pv, store, names, args, threshold)
            key = (res['f1'], res['recall'])
            if best is None or key > best[0]:
                best = (key, alpha, threshold, res)
    _, alpha, threshold, val_res = best
    print(f'选用融合 alpha={alpha} threshold={threshold} | val P {val_res["precision"]} R {val_res["recall"]} F1 {val_res["f1"]}', flush=True)

    results = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               'selected': {'alpha': alpha, 'threshold': threshold},
               'val': {'dense': evaluate_probs(val_d, store, names, args, threshold) if val_d is not None else None,
                       'window': evaluate_probs(val_w, store, names, args, threshold) if val_w is not None else None,
                       'fusion': val_res},
               'test': {'dense': evaluate_probs(test_d, store, names, args, threshold) if test_d is not None else None,
                        'window': evaluate_probs(test_w, store, names, args, threshold) if test_w is not None else None,
                        'fusion': evaluate_probs(combined(test_d, test_w, alpha), store, names, args, threshold)}}
    for split in ('val', 'test'):
        for name, res in results[split].items():
            if res is not None:
                print(f'{split} {name} | P {res["precision"]} R {res["recall"]} F1 {res["f1"]} | '
                      f'err {res["boundary_error_seconds"].get("mean")}s', flush=True)
    (out / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{out}', flush=True)


if __name__ == '__main__':
    main()
