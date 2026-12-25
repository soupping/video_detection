"""pixi run --locked python -u localize_v10.py：固定 V9-B 的逐项消融，仅 train/val。"""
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
import localize_v6 as v6
import localize_v7 as v7

BASE = Path('runs/localization/v9-20261223-140327/B-tsm16')
FLOOR = 0.10


def _short_loss(outputs, y, pw):
    # 保留原损失；对持续不足一秒的正例额外监督分类与两端距离。
    loss = v7.objective(outputs, y, pw)
    for i, (logits, offsets) in enumerate(outputs[:2]):
        z = y[:, :, i]
        target = z[..., 1:]
        mask = z[..., 0] * (target.sum(-1) < 1)
        logits = logits.float().repeat_interleave(2**i, 1)[:, :z.size(1)]
        offsets = offsets.repeat_interleave(2**i, 1)[:, :z.size(1)]
        cls = (F.softplus(-logits) * pw * mask).mean()
        err = F.smooth_l1_loss(offsets, target, reduction='none', beta=0.5)
        loss = loss + (cls + 0.1 * (err.sum(-1)*mask).sum()/z[..., 0].sum().clamp_min(1))/len(outputs)
    return loss


@torch.inference_mode()
def _peaks(model, store, vid, window, alpha, narrow=False):
    times = store.times[vid]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(store[vid][0].cuda().float()[None])
    levels = []
    for i, (logits, offsets) in enumerate(outputs):
        step = 2**i
        idx = np.arange(0, len(times), step)
        ends = np.minimum(idx+step, len(times))
        anchors = (times[idx]+times[ends-1])/2
        prior = (np.add.reduceat(window, idx, axis=0)/(ends-idx)[:, None]).astype(np.float32)
        raw = logits[0].float().sigmoid().cpu().numpy()
        prob = alpha*raw + (1-alpha)*prior
        kernel = 3 if narrow and i < 2 else 5
        peaks = F.max_pool1d(torch.from_numpy(prob.T)[None], kernel, 1, kernel//2)[0].numpy().T
        k, c = np.nonzero((prob >= FLOOR) & (prob == peaks))
        bounds = offsets[0].cpu().numpy()[k, c]
        spans = (anchors[k, None] + bounds*[-1, 1]).clip(0, times[-1])
        # 保留峰值周围各时刻的同类分数，供质量头判断边界和峰的宽度。
        neighbors = np.clip(k[:, None] + np.array([-8, -4, -2, -1, 1, 2, 4, 8]), 0, len(idx)-1)
        levels.append(np.column_stack((c, spans, prob[k,c], raw[k,c], prior[k,c],
                                       np.full(len(c), i), bounds, prob[neighbors,c[:,None]])))
    data = np.concatenate(levels)
    return data[np.argsort(data[:,0], kind='stable')]


def _groups(data):
    classes, starts = np.unique(data[:,0].astype(int), return_index=True)
    for c, group in zip(classes, np.split(data, starts[1:])):
        yield c, group


def _targets(data, truth):
    # 每个峰只与同类标注比较，质量目标为最大 IoU 和该配对的双端达标标志。
    targets = []
    for c, group in _groups(data):
        gt = np.asarray([(a,b) for label,_,_,a,b in truth if label == c])
        if not len(gt):
            targets.append(np.zeros((len(group), 2)))
            continue
        s, e = group[:,1:3].T[:, :, None]
        a, b = gt.T
        iou = np.maximum(0, np.minimum(e,b)-np.maximum(s,a))/np.maximum(1e-8, np.maximum(e,b)-np.minimum(s,a))
        j = iou.argmax(1)
        best = iou[np.arange(len(group)), j]
        error = np.abs(group[:,1:3]-gt[j]).max(1)
        targets.append(np.column_stack((best, (best >= .3) & (error <= 1))))
    return np.concatenate(targets) if targets else np.empty((0,2))


def _calibrate(store, ids, args, alpha, out, writer):
    # 两个分支都重新拟合，内部留出集从未参与这两个模型的训练。
    order = ids.copy()
    random.Random(args.seed).shuffle(order)
    held, fit = order[:max(1,len(ids)//5)], order[max(1,len(ids)//5):]
    torch.manual_seed(args.seed)
    window = v4.train_window(*v4.build_window_data(fit, store, store.names, args), store.names, args)
    model = v7.train('B', store, fit, {}, args, alpha, out, writer)
    scores = [[] for _ in store.names]
    for v in held:
        data = _peaks(model, store, v, v4.predict_window(window, v, store, args), alpha)
        for c, _, _, a, b in store.intervals[v]:
            group = data[data[:,0] == c]
            s,e = group[:,1:3].T
            valid = np.minimum(e,b)-np.maximum(s,a) >= .3*(np.maximum(e,b)-np.minimum(s,a))
            scores[c].append(float(group[valid,3].max(initial=0)))
    # 按真值可达分数的类间差异调整阈值；少样本类向全局均值收缩。
    mean = np.mean([s for group in scores for s in group])
    typical = np.array([(sum(g)+20*mean)/(len(g)+20) for g in scores])
    factors = np.clip(mean/typical, .75, 1.5)
    (out/'calibration.json').write_text(json.dumps(dict(held=held, fit=fit, classes=store.names,
        thresholds=(.3/factors).tolist(), counts=list(map(len,scores))), indent=2))
    return factors


class QualityHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(65, 16)
        self.net = nn.Sequential(nn.Linear(30,64), nn.GELU(), nn.Linear(64,32), nn.GELU(), nn.Linear(32,2))

    def forward(self, x):
        return self.net(torch.cat((self.label(x[:,0].long()), x[:,3:]), 1))


def _quality(model, window, store, ids, args, alpha, out, writer, tag, narrow=False):
    torch.manual_seed(args.seed)
    head = QualityHead().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    samples = []
    for v in ids:
        data = _peaks(model, store, v, v4.predict_window(window, v, store, args), alpha, narrow)
        samples.append(np.column_stack((data, _targets(data, store.intervals[v]))).astype(np.float32))
    train = torch.from_numpy(np.concatenate(samples)).cuda()
    del samples
    weight = ((1-train[:,-1].mean())/train[:,-1].mean().clamp_min(1e-6)).clamp(1,20)
    for epoch in range(1, args.epochs+1):
        total = torch.zeros((), device='cuda')
        for idx in torch.randperm(len(train), device='cuda').split(4096):
            batch = train[idx]
            logits = head(batch[:,:-2])
            loss = F.binary_cross_entropy_with_logits(logits[:,0], batch[:,-2])
            loss = loss + F.binary_cross_entropy_with_logits(logits[:,1], batch[:,-1], pos_weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(idx)
        value = total.item()/len(train)
        print(tag, epoch, 'quality loss', round(value,5), flush=True)
        writer.add_scalar(f'{tag}/quality_loss', value, epoch)
    torch.save(head.state_dict(), out/f'{tag}-quality.pt')
    return head.eval()


@torch.inference_mode()
def _decode(peaks, factors=None, soft=False, head=None):
    events = {}
    for v, data in peaks.items():
        scores = data[:,3].copy()
        if head is not None:
            q = head(torch.as_tensor(data, device='cuda', dtype=torch.float32)).sigmoid().cpu().numpy()
            scores *= .5 + q[:,0] + .5*q[:,1]
        if factors is not None:
            scores *= factors[data[:,0].astype(int)]
        selected = []
        for c, group in _groups(np.column_stack((data[:,:3],scores))):
            group = group[group[:,3] >= FLOOR]
            selected.extend(v6.suppress(c, group[:,1:3], group[:,3], FLOOR, soft))
        events[v] = selected
    return events


def _budget(events, store, fp):
    # 每增加一个候选，贪心一对一匹配的 TP 至多增加一个。保留原顺序，避免 IoU 同分时改变配对。
    ranked = sorted((e for items in events.values() for e in items), key=lambda e:-e['score'])
    ntruth = sum(len(store.intervals[v]) for v in events)
    low, high = fp, min(len(ranked), fp+ntruth)
    while low <= high:
        n = (low+high)//2
        keep = {id(e) for e in ranked[:n]}
        subset = ((v,[e for e in items if id(e) in keep]) for v,items in events.items())
        row = v6.event_metrics(subset, store, ranked[n-1]['score'])
        if row['fp'] == fp:
            return row
        if row['fp'] < fp:
            low = n+1
        else:
            high = n-1
    raise ValueError('候选不足或无法精确达到误报预算')


def main():
    torch.set_num_threads(2)
    split = json.loads((BASE.parent/'split.json').read_text())
    ids, val = split['train'], split['val']
    args = Namespace(**json.loads((v6.BASE/'results.json').read_text())['config'])
    names, gt = v4.load_class_intervals()
    store = v6.Store(names, gt, ids+val, v6.MT.with_name(v6.MT.name+'_B-tsm16'))
    ck = torch.load(BASE/'B.pt', weights_only=True)
    alpha = ck['alpha']
    model = v7.Detector(True).cuda().eval()
    model.load_state_dict(ck['model'])
    window = v4.WindowClassifier(args.dim,args.window_hidden,len(names)).cuda().eval()
    window.load_state_dict(torch.load(BASE/'window.pt', weights_only=True))
    windows = {v:v4.predict_window(window,v,store,args) for v in val}
    out = BASE.parent.parent / f'v10-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out, 'train',len(ids),'val',len(val),flush=True)
    (out/'split.json').write_text(json.dumps(dict(train=ids,val=val)))
    results = {}
    reference = json.loads((BASE/'B-12.json').read_text())[0]

    def collect(detector, narrow=False):
        return {v:_peaks(detector,store,v,windows[v],alpha,narrow) for v in val}

    def report(tag, events):
        fixed = v6.event_metrics(((v,[e for e in items if e['score']>=.3]) for v,items in events.items()),store,.3)
        if tag == 'V9-B' and fixed != reference:
            raise ValueError(f'基线未复现: {fixed}')
        equal = fixed if fixed['fp'] == reference['fp'] else _budget(events,store,reference['fp'])
        results[tag] = dict(fixed=fixed, equal_fp=equal)
        (out/'results.json').write_text(json.dumps(results,indent=2))
        for key in ('recall','recall_1s','precision','fp'):
            writer.add_scalar(f'equal_fp/{key}', equal[key], len(results)-1)
        writer.flush()
        print(tag, 'equal_fp', equal, flush=True)

    with SummaryWriter(out) as writer:
        peaks = collect(model)
        report('V9-B', _decode(peaks))
        report('B', _decode(collect(model,True)))
        report('C', _decode(peaks,soft=True))
        with SummaryWriter(out/'internal') as inner:
            factors = _calibrate(store,ids,args,alpha,out,inner)
        report('A', _decode(peaks,factors))
        head = _quality(model,window,store,ids,args,alpha,out,writer,'D')
        report('D', _decode(peaks,head=head))
        short = v7.train('B',store,ids,{},args,alpha,out,writer,loss_fn=_short_loss)
        torch.save(dict(model=short.state_dict(),alpha=alpha,epoch=args.epochs),out/'E.pt')
        report('E', _decode(collect(short)))
        chosen = [k for k in 'ABCDE' if results[k]['equal_fp']['strict_tp'] > reference['strict_tp']]
        print('F selected', chosen, flush=True)
        (out/'selected.json').write_text(json.dumps(chosen))
        if len(chosen) >= 2:
            detector = short if 'E' in chosen else model
            narrow = 'B' in chosen
            if 'D' in chosen and (narrow or 'E' in chosen):
                head = _quality(detector,window,store,ids,args,alpha,out,writer,'F',narrow)
            report('F', _decode(collect(detector,narrow),factors if 'A' in chosen else None,
                                'C' in chosen,head if 'D' in chosen else None))
        else:
            print('不足两项有效改动，无独立组合可评估', flush=True)


if __name__ == '__main__':
    main()
