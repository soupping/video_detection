"""仅训练 C（全视频查询）和 D（冻结 C 后局部精修）。pixi run python -u localize_v8.py"""
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from localize_v3 import load_class_intervals
from localize_v6 import Store, MT, event_metrics, log_rows
from localize_v7 import PREVIOUS

DIM = 128
QUERIES = 768
EPOCHS = 12
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75)


def sample(features, positions):
    """按归一化时间连续插值，输出 [查询数, 采样点, 通道]。"""
    grid = torch.stack((2 * positions - 1, torch.zeros_like(positions)), -1)
    values = F.grid_sample(features[:, None, :][None], grid[None],
                           padding_mode='border', align_corners=True)
    return values[0].permute(1, 2, 0)


class QueryDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2048, DIM), nn.LayerNorm(DIM), nn.GELU())
        self.context = nn.Sequential(nn.Conv1d(DIM, DIM, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(DIM, DIM, 5, padding=4, dilation=2))
        self.queries = nn.Parameter(torch.randn(QUERIES, DIM) * 0.02)
        self.reference = nn.Parameter(torch.logit((torch.arange(QUERIES) + 0.5) / QUERIES))
        self.log_width = nn.Parameter(torch.linspace(-0.7, 2.1, 4).repeat(QUERIES // 4))
        self.position = nn.Linear(2, DIM)
        self.attention = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.offset = nn.Linear(DIM, 8)
        self.weights = nn.Linear(DIM, 8)
        self.update = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM), nn.GELU())
        self.delta = nn.Linear(DIM, 2)
        self.classes = nn.Linear(DIM, 66)  # 末类为无动作
        self.register_buffer('points', torch.linspace(-0.75, 0.75, 8))

    def forward(self, x, duration):
        h = self.encoder(x).T
        h = h + self.context(h)
        center = self.reference.sigmoid()
        width = self.log_width.exp() / duration
        q = self.queries + self.position(torch.stack((center, width), -1))
        q = q + sample(h, center[:, None])[:, 0]
        q = q + self.attention(q, q, q, need_weights=False)[0]
        points = center[:, None] + width[:, None] * (self.points + self.offset(q).tanh())
        local = (sample(h, points) * self.weights(q).softmax(-1)[..., None]).sum(1)
        q = q + self.update(q + local) + local
        shift, scale = self.delta(q).unbind(-1)
        center = (center + shift.tanh() * width).clamp(0, 1) * duration
        radius = 0.5 * width * duration * scale.clamp(-4, 4).exp()
        spans = torch.stack((center - radius, center + radius), -1).clamp(0, duration)
        return self.classes(q), spans


def overlap(a, b):
    start = torch.maximum(a[..., 0], b[..., 0])
    end = torch.minimum(a[..., 1], b[..., 1])
    extent = torch.maximum(a[..., 1], b[..., 1]) - torch.minimum(a[..., 0], b[..., 0])
    return (end-start).clamp_min(0) / extent.clamp_min(1e-6)


@torch.no_grad()
def match(logits, spans, labels, truth):
    if len(truth) > len(spans):
        raise ValueError('真实动作数超过查询数')
    distance = torch.cdist(spans, truth, p=1)
    cost = distance + 3 * (1-overlap(spans[:, None], truth)) - 2 * logits.softmax(-1)[:, labels]
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    return (torch.as_tensor(rows, device=spans.device), torch.as_tensor(cols, device=spans.device))


def detection_loss(logits, spans, labels, truth):
    rows, cols = match(logits, spans, labels, truth)
    target = labels.new_full((len(spans),), 65)
    target[rows] = labels[cols]
    ce = F.cross_entropy(logits, target, reduction='none')
    background = ce[target == 65].sum() / max(1, len(spans)-len(rows))
    if not len(rows):
        return background
    pred, gt = spans[rows], truth[cols]
    return (ce[rows].mean() + background + F.smooth_l1_loss(pred, gt, beta=0.5)
            + 2 * (1-overlap(pred, gt)).mean())


class Refiner(nn.Module):
    """只根据候选类别和两端附近的视觉特征预测有符号秒数修正。"""
    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(2048, 48), nn.LayerNorm(48), nn.GELU())
        self.label = nn.Embedding(65, 32)
        self.head = nn.Sequential(nn.Linear(2 * 17 * 48 + 33, 128), nn.GELU(), nn.Linear(128, 2))
        self.register_buffer('grid', torch.linspace(-2, 2, 17))

    def forward(self, x, duration, spans, labels):
        pos = (spans[..., None] + self.grid).flatten(1) / duration
        local = sample(self.proj(x).T, pos).flatten(1)
        inputs = torch.cat((local, self.label(labels), spans.diff().log1p()), 1)
        adjusted = (spans + 2 * self.head(inputs).tanh()).clamp(0, duration)
        return torch.where((adjusted[:, 1:] > adjusted[:, :1]), adjusted, spans)


def predictions(logits):
    return logits.softmax(-1)[:, :65].max(-1)


@torch.no_grad()
def evaluate(stage, model, data, val, cache, store, out, writer, epoch):
    model.eval()
    events = {}
    for v in val:
        x, duration, _, _ = data[v]
        if stage == 'C':
            logits, spans = model(x, duration)
            scores, labels = predictions(logits)
        else:
            scores, labels, spans = cache[v]
            spans = model(x, duration, spans, labels)
        keep = scores >= min(THRESHOLDS)
        events[v] = [dict(class_id=c, score=p, start=s, end=e) for c, p, (s, e) in
                     zip(labels[keep].tolist(), scores[keep].tolist(), spans[keep].tolist())]
    rows = []
    for t in THRESHOLDS:
        selected = ((v, [e for e in items if e['score'] >= t]) for v, items in events.items())
        rows.append(event_metrics(selected, store, t))
    best = log_rows(stage, rows, out, writer, epoch)
    return best, events


def train(stage, model, data, split, cache, store, out, writer):
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        order = split['train'].copy()
        random.Random(42 + epoch).shuffle(order)
        total = torch.zeros((), device='cuda')
        positives = 0
        for v in order:
            x, duration, labels, truth = data[v]
            opt.zero_grad(set_to_none=True)
            if stage == 'C':
                loss = detection_loss(*model(x, duration), labels, truth)
                positives += len(truth)
            else:
                spans, classes, gt = cache[v]
                if not len(gt):
                    continue
                refined = model(x, duration, spans, classes)
                loss = F.smooth_l1_loss(refined, gt, beta=0.5) + (1-overlap(refined, gt)).mean()
                positives += len(gt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        if not positives:
            raise RuntimeError('没有正样本，停止训练')
        schedule.step()
        value = total.item()/len(order)
        writer.add_scalar(f'{stage}/loss', value, epoch)
        print(f'{stage} {epoch}/{EPOCHS} loss {value:.4f} 正样本 {positives}', flush=True)
        if epoch % 3 == 0:
            row, events = evaluate(stage, model, data, split['val'], cache, store, out, writer, epoch)
            if row['f2_1s'] > best:
                best = row['f2_1s']
                torch.save(dict(model=model.state_dict(), epoch=epoch, val=row), out/f'{stage}.pt')
                (out/f'{stage}-events.json').write_text(json.dumps(events))


@torch.no_grad()
def freeze_candidates(model, data, split):
    model.eval()
    cache = {}
    for v, (x, duration, labels, truth) in data.items():
        logits, spans = model(x, duration)
        scores, classes = predictions(logits)
        if v in split['val']:
            cache[v] = scores, classes, spans
        else:
            rows, cols = match(logits, spans, labels, truth)
            cache[v] = spans[rows], classes[rows], truth[cols]
    return cache


def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    split = json.loads((PREVIOUS/'split.json').read_text())
    names, gt = load_class_intervals()
    store = Store(names, gt, split['train']+split['val'], MT)
    data = {}
    for v, times in store.times.items():
        gt_v = store.intervals[v]
        labels = torch.tensor([c for c, *_ in gt_v], device='cuda', dtype=torch.long)
        truth = torch.tensor([(a, b) for _, _, _, a, b in gt_v], device='cuda', dtype=torch.float32).reshape(-1, 2)
        data[v] = store[v][0].cuda().float(), float(times[-1]), labels, truth
    out = Path('runs/localization') / f'query-cd-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    (out/'split.json').write_text(json.dumps(split))
    print(out, '训练', len(split['train']), '验证', len(split['val']), flush=True)
    with SummaryWriter(out) as writer:
        detector = QueryDetector().cuda()
        train('C', detector, data, split, None, store, out, writer)
        ckpt = torch.load(out/'C.pt', weights_only=True)
        detector.load_state_dict(ckpt['model'])
        print('D 冻结 C 第', ckpt['epoch'], '轮', flush=True)
        cache = freeze_candidates(detector, data, split)
        train('D', Refiner().cuda(), data, split, cache, store, out, writer)


if __name__ == '__main__':
    main()
