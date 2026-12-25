"""MultiTHUMOS 验证集逐项消融。运行 pixi run python -u localize_v6.py。"""
import json
import random
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import localize_v4 as v4
from localize_v3 import load_class_intervals, match_events
from localize_real import CACHE, split_ids

BASE = Path('runs/localization/localize-v4-full')
MT = CACHE.with_name('features_multithumos_mt')
THRESHOLDS = (0.3, 0.45, 0.6, 0.75)


class Store(v4.Store):
    def __init__(self, names, gt, ids, folder):
        super().__init__(names, gt)
        for vid in ids:
            data = torch.load(folder / f'{vid}.pt', map_location='cpu', weights_only=False)
            times = np.asarray(data['times'], dtype=np.float32)
            self.times[vid] = times
            self.intervals[vid] = v4.intervals_frames(times, gt[vid])
            self.cache[vid] = data['features'].half(), v4.dense_labels(times, gt[vid])


class Detector(v4.DenseTemporalHead):
    def __init__(self, stage):
        super().__init__()
        self.pyramid = stage in ('C', 'D')
        self.bounds = nn.Linear(256, 2 * 65) if stage == 'D' else None

    def forward(self, x):
        h = self.input(x).transpose(1, 2)
        levels = []
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if i and self.pyramid:
                h = F.avg_pool1d(h, 2, ceil_mode=True)
            h = h + F.gelu(norm(conv(h)))
            if self.pyramid:
                levels.append(h if not i else F.interpolate(h, size=x.size(1), mode='linear', align_corners=False))
        if levels:
            h = sum(levels) / len(levels)
        h = h.transpose(1, 2)
        offsets = None if self.bounds is None else F.softplus(self.bounds(h).float().unflatten(-1, (65, 2)))
        return self.head(h), offsets


def distances(store, vid):
    times = store.times[vid]
    target = np.zeros((len(times), 65, 2), dtype=np.float32)
    for c, s, e, a, b in sorted(store.intervals[vid], key=lambda t: t[3] - t[4]):
        t = times[s:e+1]
        target[s:e+1, c, 0] = t - a
        target[s:e+1, c, 1] = b - t
    return torch.from_numpy(target)


def suppress(cid, spans, scores, threshold, soft):
    events = []
    while len(scores):
        i = scores.argmax()
        a, b = spans[i]
        events.append(dict(class_id=cid, start=float(a), end=float(b), score=float(scores[i])))
        left, right = spans.T
        overlap = np.maximum(0, np.minimum(b, right) - np.maximum(a, left))
        iou = overlap / np.maximum(1e-8, np.maximum(b, right) - np.minimum(a, left))
        if soft:
            scores = scores * np.exp(-iou ** 2 / 0.5)
        else:
            scores = np.where(iou >= 0.5, 0, scores)
        scores[i] = 0
        keep = scores >= threshold
        spans, scores = spans[keep], scores[keep]
    return events


def decode(prob, offsets, times, threshold, soft):
    if offsets is None:
        return v4.decode_events(prob, times, threshold)
    events = []
    # 局部峰值可在同一段连续高分中提出多个重复动作。
    peaks = F.max_pool1d(torch.from_numpy(prob.T)[None], 5, 1, 2)[0].numpy().T
    for c in range(prob.shape[1]):
        idx = np.flatnonzero((prob[:, c] >= threshold) & (prob[:, c] == peaks[:, c]))
        if not len(idx):
            continue
        spans = times[idx, None] + offsets[idx, c] * [-1, 1]
        events.extend(suppress(c, spans.clip(0, times[-1]), prob[idx, c], threshold, soft))
    return events


def metrics(predictions, store, threshold, soft=False):
    events = ((vid, decode(prob, offsets, store.times[vid], threshold, soft))
              for vid, (prob, offsets) in predictions.items())
    return event_metrics(events, store, threshold)


def event_metrics(events_by_video, store, threshold):
    hits = strict = count = total = 0
    for vid, events in events_by_video:
        truth = store.intervals[vid]
        tp, _, _, pairs = match_events(events, truth, 0.3)
        hits += tp
        count += len(events)
        total += len(truth)
        strict += sum(max(abs(p['start'] - t[3]), abs(p['end'] - t[4])) <= 1 for p, t, _ in pairs)
    return dict(threshold=threshold, truth=total, fp=count-hits, tp=hits, strict_tp=strict,
                precision=round(100*hits/max(count, 1), 2), recall=round(100*hits/total, 2),
                recall_1s=round(100*strict/total, 2), precision_1s=round(100*strict/max(count, 1), 2),
                f2_1s=round(500*strict/(4*total+count), 3))


@torch.inference_mode()
def predict(model, store, windows, alpha):
    model.eval()
    result = {}
    for vid, window in windows.items():
        x = store[vid][0].cuda().float()[None]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, bounds = model(x)
        prob = alpha * logits[0].float().sigmoid().cpu().numpy() + (1-alpha) * window
        result[vid] = prob, None if bounds is None else bounds[0].cpu().numpy()
    return result


def report(stage, predictions, store, out, writer, epoch):
    rows = [metrics(predictions, store, t, stage == 'E') for t in THRESHOLDS]
    return log_rows(stage, rows, out, writer, epoch)


def log_rows(stage, rows, out, writer, epoch):
    best = max(rows, key=lambda r: (r['f2_1s'], r['recall_1s']))
    print(stage, epoch, best, flush=True)
    for key, value in best.items():
        writer.add_scalar(f'{stage}/{key}', value, epoch)
    writer.flush()
    (out / f'{stage}-{epoch}.json').write_text(json.dumps(rows, indent=2))
    return best


def train(stage, store, ids, windows, args, alpha, out, writer):
    torch.manual_seed(args.seed)
    model = Detector(stage).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.dense_lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pos = sum(store[v][1].sum(0) for v in ids)
    n = sum(len(store[v][1]) for v in ids)
    pw = torch.tensor(np.clip((n-pos)/np.maximum(pos, 1), 1, 20), device='cuda', dtype=torch.float32)
    best = -1
    path = out / f'{stage}.pt'
    for epoch in range(1, args.epochs+1):
        model.train()
        torch.manual_seed(args.seed + epoch)
        order = ids.copy()
        random.Random(args.seed + epoch).shuffle(order)
        running = torch.zeros((), device='cuda')
        steps = 0
        for vid in order:
            x, y = store[vid]
            arrays = [x.cuda(), torch.from_numpy(y).cuda()]
            if model.bounds is not None:
                arrays.append(distances(store, vid).cuda())
            size = min(args.chunk, len(x))
            starts = list(range(0, len(x)-size+1, args.chunk//2))
            if starts[-1] != len(x)-size:
                starts.append(len(x)-size)
            for i in range(0, len(starts), args.batch):
                chunk = starts[i:i+args.batch]
                xb, yb, *target = [torch.stack([a[s:s+size] for s in chunk]).float() for a in arrays]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, offsets = model(xb)
                    loss = F.binary_cross_entropy_with_logits(logits.float(), yb, pos_weight=pw)
                if target:
                    err = F.smooth_l1_loss(offsets, target[0], reduction='none', beta=0.5)
                    loss = loss + 0.1 * (err.sum(-1)*yb).sum()/yb.sum().clamp_min(1)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                running += loss.detach()
                steps += 1
        schedule.step()
        value = running.item()/steps
        writer.add_scalar(f'{stage}/loss', value, epoch)
        print(f'{stage} {epoch}/{args.epochs} loss {value:.4f}', flush=True)
        if epoch % 3 == 0:
            predictions = predict(model, store, windows, alpha)
            row = report(stage, predictions, store, out, writer, epoch)
            if row['f2_1s'] > best:
                best = row['f2_1s']
                torch.save(dict(model=model.state_dict(), epoch=epoch, val=row, stage=stage, alpha=alpha), path)
    if stage == 'D':
        ckpt = torch.load(path, weights_only=True)
        model.load_state_dict(ckpt['model'])
        report('E', predict(model, store, windows, alpha), store, out, writer, ckpt['epoch'])


def main():
    cfg = json.loads((BASE / 'results.json').read_text())
    args = Namespace(**cfg['config'])
    alpha = cfg['selected']['alpha']
    names, gt = load_class_intervals()
    ids = v4.complete_ids(sorted(v for v in gt if v.startswith('video_validation_')))
    train_ids, val = split_ids(ids, 40)
    out = BASE.parent / f'v6-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out, '训练', len(train_ids), '验证', len(val), flush=True)
    (out / 'split.json').write_text(json.dumps(dict(train=train_ids, val=val)))
    with SummaryWriter(out) as writer:
        for folder, stages in [(CACHE, 'A'), (MT, 'BCD')]:
            store = Store(names, gt, ids, folder)
            torch.manual_seed(args.seed)
            window = v4.train_window(*v4.build_window_data(train_ids, store, names, args), names, args)
            torch.save(window.state_dict(), out / f'{stages}-window.pt')
            def predict_windows(net):
                return {v: v4.predict_window(net, v, store, args) for v in val}
            if stages == 'A':
                original = v4.WindowClassifier().cuda()
                original.load_state_dict(torch.load(BASE / 'window.pt', weights_only=True)['model'])
                dense = Detector('A').cuda()
                dense.load_state_dict(torch.load(BASE / 'dense_best.pt', weights_only=True)['model'])
                report('V4', predict(dense, store, predict_windows(original), alpha), store, out, writer, 0)
            windows = predict_windows(window)
            for stage in stages:
                train(stage, store, train_ids, windows, args, alpha, out, writer)
            del store


if __name__ == '__main__':
    main()
