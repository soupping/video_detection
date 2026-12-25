"""pixi run python -u localize_v7.py：V6-D 对照，A 中心、B 分层、C 组合、D 专家复核。"""
import json
import random
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

import localize_v4 as v4
import localize_v6 as v6
from experts import Expert
from localize_real import VIDEOS
from localize_v5 import classify_frames, extract_candidate_frames

PREVIOUS = Path('runs/localization/v6-20261223-074512')
EXPERT = Path('runs/experts/action-mt-20261222-224241/best.pt')
RANGES = ((0, 1), (0.5, 2), (1, 4), (2, 8), (4, float('inf')))


class Detector(v6.Detector):
    def __init__(self, multi):
        super().__init__('D')
        self.multi = multi
        if multi:
            self.head = nn.ModuleList([self.head] + [nn.Linear(256, 65) for _ in RANGES[1:]])
            self.bounds = nn.ModuleList([self.bounds] + [nn.Linear(256, 130) for _ in RANGES[1:]])

    def forward(self, x):
        if not self.multi:
            return [super().forward(x)]
        h = self.input(x).transpose(1, 2)
        outputs = []
        for i, (head, bounds) in enumerate(zip(self.head, self.bounds)):
            if i:
                h = F.avg_pool1d(h, 2, ceil_mode=True)
            if i < len(self.convs):
                h = h + F.gelu(self.norms[i](self.convs[i](h)))
            z = h.transpose(1, 2)
            outputs.append((head(z), F.softplus(bounds(z).float().unflatten(-1, (65, 2)))))
        return outputs


def targets(times, intervals, center, multi):
    ranges = RANGES if multi else [(0, float('inf'))]
    # 每个时间点按类别分别监督。重叠的同类动作优先保留短动作。
    y = np.zeros((len(times), len(ranges), 65, 3), np.float32)
    for c, s, e, a, b in sorted(intervals, key=lambda t: t[3]-t[4]):
        duration = b-a
        if center:
            mid = (a+b)/2
            radius = min(duration/4, 0.75)
            lo, hi = times.searchsorted(mid-radius), times.searchsorted(mid+radius, 'right')
            if lo >= hi:
                lo = s + np.abs(times[s:e+1]-mid).argmin()
                hi = lo+1
            s, e = lo, hi-1
        for i, (low, high) in enumerate(ranges):
            if low <= duration <= high:
                z = y[s:e+1, i, c]
                z[:, 0] = 1
                z[:, 1] = times[s:e+1]-a
                z[:, 2] = b-times[s:e+1]
    return torch.from_numpy(y)


def objective(outputs, y, pw):
    loss = 0
    for i, (logits, offsets) in enumerate(outputs):
        # 在原时间轴监督，避免下采样漏掉短动作中心。
        z = y[:, :, i]
        if i:
            repeat = 2**i
            logits = logits.repeat_interleave(repeat, 1)[:, :z.size(1)]
            offsets = offsets.repeat_interleave(repeat, 1)[:, :z.size(1)]
        mask = z[..., 0]
        loss = loss + F.binary_cross_entropy_with_logits(logits.float(), mask, pos_weight=pw)
        err = F.smooth_l1_loss(offsets, z[..., 1:], reduction='none', beta=0.5)
        loss = loss + 0.1 * (err.sum(-1)*mask).sum()/mask.sum().clamp_min(1)
    return loss/len(outputs)


@torch.inference_mode()
def candidates(model, store, windows, alpha):
    model.eval()
    result = {}
    floor = min(v6.THRESHOLDS)
    for vid, window in windows.items():
        times = store.times[vid]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(store[vid][0].cuda().float()[None])
        grouped = [[] for _ in store.names]
        for i, (logits, offsets) in enumerate(outputs):
            step = 2**i
            idx = np.arange(0, len(times), step)
            ends = np.minimum(idx+step, len(times))
            anchors = (times[idx]+times[ends-1])/2
            prior = np.add.reduceat(window, idx, axis=0)/(ends-idx)[:, None]
            prob = alpha*logits[0].float().sigmoid().cpu().numpy() + (1-alpha)*prior.astype(np.float32)
            peaks = F.max_pool1d(torch.from_numpy(prob.T)[None], 5, 1, 2)[0].numpy().T
            bounds = offsets[0].cpu().numpy()
            for c, group in enumerate(grouped):
                k = np.flatnonzero((prob[:, c] >= floor) & (prob[:, c] == peaks[:, c]))
                if len(k):
                    spans = anchors[k, None] + bounds[k, c]*[-1, 1]
                    group.append(np.column_stack((spans.clip(0, times[-1]), prob[k, c])))
        events = []
        for c, group in enumerate(grouped):
            if group:
                data = np.concatenate(group)
                events.extend(v6.suppress(c, data[:, :2], data[:, 2], floor, False))
        result[vid] = events
    return result


def evaluate(events, store, stage, epoch, out, writer):
    rows = []
    for t in v6.THRESHOLDS:
        selected = ((v, [p for p in items if p['score'] >= t]) for v, items in events.items())
        rows.append(v6.event_metrics(selected, store, t))
    return v6.log_rows(stage, rows, out, writer, epoch)


def train(stage, store, ids, windows, args, alpha, out, writer, *, loss_fn=objective):
    center, multi = stage in 'AC', stage in 'BC'
    torch.manual_seed(args.seed)
    model = Detector(multi).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.dense_lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pos = sum(store[v][1].sum(0) for v in ids)
    n = sum(len(store[v][1]) for v in ids)
    pw = torch.tensor(np.clip((n-pos)/np.maximum(pos, 1), 1, 20), device='cuda', dtype=torch.float32)
    best = -1
    for epoch in range(1, args.epochs+1):
        model.train()
        torch.manual_seed(args.seed+epoch)
        order = ids.copy()
        random.Random(args.seed+epoch).shuffle(order)
        running = torch.zeros((), device='cuda')
        steps = 0
        for v in order:
            x = store[v][0].cuda()
            y = targets(store.times[v], store.intervals[v], center, multi).cuda()
            size = min(args.chunk, len(x))
            starts = list(range(0, len(x)-size+1, args.chunk//2))
            if starts[-1] != len(x)-size:
                starts.append(len(x)-size)
            for i in range(0, len(starts), args.batch):
                chunk = starts[i:i+args.batch]
                xb, yb = [torch.stack([a[s:s+size] for s in chunk]) for a in (x, y)]
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    outputs = model(xb.float())
                loss = loss_fn(outputs, yb, pw)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                running += loss.detach()
                steps += 1
        schedule.step()
        value = running.item()/steps
        writer.add_scalar(f'{stage}/loss', value, epoch)
        print(f'{stage} {epoch}/{args.epochs} loss {value:.4f}', flush=True)
        if windows and epoch % 3 == 0:
            events = candidates(model, store, windows, alpha)
            row = evaluate(events, store, stage, epoch, out, writer)
            if row['f2_1s'] > best:
                best = row['f2_1s']
                torch.save(dict(model=model.state_dict(), epoch=epoch, val=row, stage=stage, alpha=alpha), out/f'{stage}.pt')
                if stage == 'C':
                    (out/'C-events.json').write_text(json.dumps(dict(epoch=epoch, events=events)))
    return model.eval()


def verify(store, out, writer):
    saved = json.loads((out/'C-events.json').read_text())
    ckpt = torch.load(EXPERT, map_location='cpu', weights_only=True)
    if ckpt['names'] != store.names:
        raise ValueError('专家标签顺序不一致')
    cfg = ckpt['config']
    model = Expert('action', len(store.names), frames=cfg['frames'], weights=None, head_mlp=cfg['head_mlp'])
    model.load_state_dict(ckpt['model'])
    model.cuda().eval()
    for num, (vid, events) in enumerate(saved['events'].items(), 1):
        times = store.times[vid]
        spans = [(max(0, int(times.searchsorted(p['start'], 'right'))-1),
                  min(len(times)-1, int(times.searchsorted(p['end'])))) for p in events]
        unique = list(dict.fromkeys(spans))
        scores = {}
        for i in range(0, len(unique), 512):
            chunk = unique[i:i+512]
            frames = extract_candidate_frames(VIDEOS/f'{vid}.mp4', chunk, times, cfg['frames'], cfg['size'])
            if frames is None:
                raise ValueError(vid)
            scores.update(zip(chunk, classify_frames(model, frames)))
            del frames
        for p, span in zip(events, spans):
            p['expert'] = float(scores[span][p['class_id']])
            p['score'] *= 0.75 + 0.25*p['expert']
        print(f'D 复核 {num}/{len(saved["events"])} | {len(events)}', flush=True)
    (out/'D-events.json').write_text(json.dumps(saved))
    evaluate(saved['events'], store, 'D', saved['epoch'], out, writer)


def main():
    split = json.loads((PREVIOUS/'split.json').read_text())
    cfg = json.loads((v6.BASE/'results.json').read_text())
    args = Namespace(**cfg['config'])
    alpha = cfg['selected']['alpha']
    out = PREVIOUS.parent / f'v7-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    train_ids, val = split['train'], split['val']
    print(out, '训练', len(train_ids), '验证', len(val), flush=True)
    names, gt = v4.load_class_intervals()
    store = v6.Store(names, gt, train_ids+val, v6.MT)
    window = v4.WindowClassifier().cuda()
    window.load_state_dict(torch.load(PREVIOUS/'BCD-window.pt', weights_only=True))
    windows = {v: v4.predict_window(window, v, store, args) for v in val}
    with SummaryWriter(out) as writer:
        baseline = torch.load(PREVIOUS/'D.pt', map_location='cpu', weights_only=True)
        model = v6.Detector('D').cuda()
        model.load_state_dict(baseline['model'])
        v6.report('V6-D', v6.predict(model, store, windows, alpha), store, out, writer, baseline['epoch'])
        for stage in 'ABC':
            train(stage, store, train_ids, windows, args, alpha, out, writer)
        verify(store, out, writer)


if __name__ == '__main__':
    main()
