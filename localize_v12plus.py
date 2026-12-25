"""在 V12-D 上逐项训练 F（短动作分支）、G（类别条件查询）、H（组合）。"""
import json
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import localize_v6 as v6
from localize_v12 import evaluate, load, windows
from v12_streams import ROOT, SPLIT
from v12_improved import DetectorPlus, initialize_from_d

D_CKPT = ROOT / 'ablation' / 'D.pt'


def build_intervals(ids):
    _, gt = v6.load_class_intervals()
    out = {}
    for v in ids:
        path = v6.MT.with_name(v6.MT.name + '_B-tsm16') / f'{v}.pt'
        data = torch.load(path, map_location='cpu', weights_only=False)
        out[v] = v6.v4.intervals_frames(np.asarray(data['times']), gt[v])
    return out


def class_weights(intervals, train_ids):
    counts = torch.zeros(65)
    for v in train_ids:
        for c, *_ in intervals[v]:
            counts[int(c)] += 1
    weights = ((counts.mean() + 1) / (counts + 1)).sqrt().clamp(.5, 2.0)
    return (weights / weights.mean()).cuda()


def chunk_has_short(intervals, v, _i, start, end):
    return any((b - a) < 1.0 and a < end and b > start for _, _, _, a, b in intervals[v])


def train_stage(stage, train_data, val_data, store, weights, out):
    torch.manual_seed(42)
    model = DetectorPlus(stage).cuda()
    if D_CKPT.exists():
        initialize_from_d(model, D_CKPT)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    base = list(windows(train_data, 200))
    if stage in ('F', 'H'):
        base = base + [c for c in base if chunk_has_short(store.intervals, *c)]
    writer = SummaryWriter(out / stage)
    best = None
    for epoch in range(1, 21):
        if epoch == 18:
            opt.param_groups[0]['lr'] *= .1
        model.train()
        order = base.copy()
        random.Random(42 + epoch).shuffle(order)
        total = torch.zeros((), device='cuda')
        for j, (v, i, start, end) in enumerate(order):
            gt = [(c, max(start, a), min(end, b))
                  for c, _, _, a, b in store.intervals[v] if a < end and b > start]
            target = torch.tensor(gt, dtype=torch.float32, device='cuda').reshape(-1, 3)
            x = train_data[v][0][i:i + 256].cuda().float()
            loss = model.loss(
                model(x), target[:, 0].long(), (target[:, 1:] - start) / (end - start), end - start,
                class_weights=weights if stage in ('G', 'H') else None,
                short_weight=0.5 if stage in ('F', 'H') else 0.0,
            )
            size = min(8, len(order) - (j // 8) * 8)
            (loss / size).backward()
            if (j + 1) % 8 == 0 or j + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            total += loss.detach()
        value = total.item() / len(order)
        writer.add_scalar('loss', value, epoch)
        print(stage, epoch, 'loss', value, flush=True)
        if epoch % 5 == 0:
            torch.save(dict(model=model.state_dict(), stage=stage, epoch=epoch), out / f'{stage}.pt')
            result = evaluate(model, val_data, store)
            (out / f'{stage}-{epoch}.json').write_text(json.dumps(result, indent=2))
            print(stage, epoch, result, flush=True)
            score = result['equal_fp']['recall_1s']
            if best is None or score > best[0]:
                best = (score, epoch, result)
                torch.save(dict(model=model.state_dict(), stage=stage, epoch=epoch, val=result),
                           out / f'{stage}-best.pt')
    writer.close()
    print(stage, 'BEST', best, flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids, val = split['train'], split['val']
    intervals = build_intervals(ids + val)
    store = SimpleNamespace(intervals=intervals)
    train_data = {v: load(v, False) for v in ids}
    val_data = {v: load(v, False) for v in val}
    weights = class_weights(intervals, ids)
    out = ROOT / 'plus'
    out.mkdir(exist_ok=True)
    (out / 'split.json').write_text(json.dumps(dict(train=ids, val=val)))
    print('START V12-PLUS', out, flush=True)
    import sys
    for stage in (sys.argv[1:] or ('F', 'G', 'H')):
        print('START', stage, flush=True)
        train_stage(stage, train_data, val_data, store, weights, out)


if __name__ == '__main__':
    main()
