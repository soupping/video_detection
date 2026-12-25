"""先找候选区间，再在候选上判断动作类别并精修边界。

流程：
1. 复用 v2 定位模型生成类别无关的候选区间；
2. 候选区间整体池化特征，训练 65 类多标签分类器；
3. 候选开始/结束附近取局部特征，训练边界偏移回归器；
4. 在验证集/测试集上评估候选召回、类别检测和边界平均误差。
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from localize import decode_segments, segment_iou
from localize_real import split_ids, VIDEOS
from localize_v2 import LocalizerV2, stitch_predictions_v2, decode_clean

ANNOTATIONS = Path('data/MultiTHUMOS/multithumos/annotations')
CLASS_LIST = Path('data/MultiTHUMOS/multithumos/class_list.txt')
CACHE = Path('runs/localization/features_multithumos')
V2_CKPT = Path('runs/localization/multithumos-v2-20261222-183202/best.pt')


def class_names():
    names = []
    for line in CLASS_LIST.read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            names.append(parts[1])
    return names


def load_class_intervals():
    names = class_names()
    by_video = {}
    for cid, name in enumerate(names):
        path = ANNOTATIONS / f'{name}.txt'
        if not path.exists():
            continue
        for line in path.read_text(errors='ignore').splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if end > start:
                by_video.setdefault(parts[0], []).append((cid, start, end))
    return names, by_video


def seconds_to_frames(times, seconds):
    return int(np.searchsorted(times, seconds, 'left'))


def intervals_to_frames(times, items):
    out = []
    for cid, start, end in items:
        s = seconds_to_frames(times, start)
        e = max(s, int(np.searchsorted(times, end, 'right') - 1))
        if e < len(times):
            out.append((cid, s, e, start, end))
    return out


def proposals_from_pred(pred, max_segments=80):
    """从 v2 的 action/start/end 概率生成高召回候选。"""
    action = pred[:, 0]
    candidates = []
    for threshold in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4):
        for s, e in decode_clean(action, threshold, min_len=1, gap=2):
            candidates.append((s, e, float(action[s:e + 1].mean())))
    # 边界峰值组合，保留相邻/重叠动作的候选。
    start_peaks = _peaks(pred[:, 1], 0.15, 2)
    end_peaks = _peaks(pred[:, 2], 0.15, 2)
    for s in start_peaks:
        for e in end_peaks:
            if 4 <= e - s <= 240:
                candidates.append((s, e, float(action[s:e + 1].mean())))
    # 去重并按平均动作性排序。
    unique = []
    for s, e, score in sorted(candidates, key=lambda x: -x[2]):
        if any(segment_iou((s, e), (a, b)) >= 0.7 for a, b, _ in unique):
            continue
        unique.append((s, e, score))
        if len(unique) >= max_segments:
            break
    return [(s, e) for s, e, _ in unique]


def _peaks(prob, threshold=0.25, distance=2):
    peaks = []
    for i in np.flatnonzero(prob >= threshold):
        lo, hi = max(0, i - distance), min(len(prob), i + distance + 1)
        if prob[i] == prob[lo:hi].max() and (not peaks or i - peaks[-1] > distance):
            peaks.append(int(i))
    return peaks


def mean_feature(features, s, e):
    return features[s:e + 1].mean(0)


def local_feature(features, center, radius=3):
    lo, hi = max(0, center - radius), min(len(features), center + radius + 1)
    return features[lo:hi].mean(0)


def candidate_feature(features, s, e):
    seg = mean_feature(features, s, e)
    start = local_feature(features, s)
    end = local_feature(features, e)
    return torch.cat([seg, start, end], 0)


class CandidateClassifier(nn.Module):
    def __init__(self, dim=2048, classes=65, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(x)


class BoundaryRefiner(nn.Module):
    def __init__(self, dim=2048 * 3, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, x):
        return torch.tanh(self.net(x)) * 24.0


def build_training_data(train_ids, preds, features_cache, gt, max_neg=8000):
    xs, ys, pos_xs, offsets = [], [], [], []
    rng = random.Random(42)
    for vid in train_ids:
        if vid not in preds or vid not in gt:
            continue
        features = torch.load(Path(features_cache) / f'{vid}.pt',
                              map_location='cpu', weights_only=False)
        feats = features['features'].float()
        times = features['times']
        truth = intervals_to_frames(times, gt[vid])
        if not truth:
            continue
        props = proposals_from_pred(preds[vid])
        # 训练时把真实区间也加入正样本，保证分类器见过所有类别。
        props = list(dict.fromkeys(props + [(s, e) for _, s, e, _, _ in truth]))
        for s, e in props:
            seg = mean_feature(feats, s, e)
            label = torch.zeros(len(class_names()))
            best_iou, best = 0.0, None
            for cid, ts, te, _, _ in truth:
                iou = segment_iou((s, e), (ts, te))
                if iou >= 0.5:
                    label[cid] = 1.0
                if iou > best_iou:
                    best_iou, best = iou, (cid, ts, te)
            if label.sum() > 0:
                xs.append(seg)
                ys.append(label)
                if best is not None:
                    pos_xs.append(candidate_feature(feats, s, e))
                    offsets.append(torch.tensor([best[1] - s, best[2] - e], dtype=torch.float32))
            elif best_iou < 0.1 and len(xs) < max_neg * 2:
                xs.append(seg)
                ys.append(label)
    if not xs:
        raise ValueError('没有候选训练样本')
    return (torch.stack(xs), torch.stack(ys),
            torch.stack(pos_xs) if pos_xs else None,
            torch.stack(offsets) if offsets else None)


def train_classifier(x, y, epochs=15, batch=64, lr=1e-3, device='cuda'):
    model = CandidateClassifier(x.size(1), y.size(1)).to(device)
    pos = y.sum(0).clamp_min(1)
    neg = len(y) - y.sum(0)
    pos_weight = (neg / pos).clamp(1.0, 10.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(xb)
        print(f'classifier {epoch}/{epochs} loss {total / len(x):.4f}', flush=True)
    return model


def train_refiner(x, offsets, epochs=15, batch=64, lr=1e-3, device='cuda'):
    model = BoundaryRefiner(x.size(1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(x, offsets), batch_size=batch, shuffle=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.smooth_l1_loss(pred, yb, beta=2.0)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(xb)
        print(f'refiner {epoch}/{epochs} loss {total / len(x):.4f}', flush=True)
    return model


def predict_video(vid, pred, features_cache, classifier, refiner, threshold=0.3,
                  iou_nms=0.3, device='cuda', max_per_class=3):
    features = torch.load(Path(features_cache) / f'{vid}.pt',
                          map_location='cpu', weights_only=False)
    feats = features['features'].float()
    times = features['times']
    props = proposals_from_pred(pred)
    if not props:
        return []
    x = torch.stack([mean_feature(feats, s, e) for s, e in props]).to(device)
    with torch.inference_mode():
        scores = classifier(x).sigmoid().cpu()
        if refiner is not None:
            ref_x = torch.stack([candidate_feature(feats, s, e) for s, e in props]).to(device)
            offsets = refiner(ref_x).cpu().numpy()
        else:
            offsets = np.zeros((len(props), 2), dtype=np.float32)
    events = []
    for i, (s, e) in enumerate(props):
        ds, de = offsets[i]
        rs = int(round(s + ds))
        re = int(round(e + de))
        rs = max(0, min(len(times) - 1, rs))
        re = max(rs, min(len(times) - 1, re))
        start_s = float(times[rs])
        end_s = float(times[re])
        if end_s <= start_s:
            continue
        for cid in torch.nonzero(scores[i] >= threshold, as_tuple=False).flatten().tolist():
            events.append({'class_id': cid, 'start': start_s, 'end': end_s,
                           'score': float(scores[i, cid]), 'candidate': (s, e)})
    # 每类 NMS。
    kept = []
    for cid in sorted({e['class_id'] for e in events}):
        items = sorted([e for e in events if e['class_id'] == cid],
                       key=lambda x: -x['score'])
        chosen = []
        for item in items:
            if any(temporal_iou((item['start'], item['end']), (c['start'], c['end'])) >= iou_nms
                   for c in chosen):
                continue
            chosen.append(item)
            if len(chosen) >= max_per_class:
                break
        kept.extend(chosen)
    return kept


def temporal_iou(a, b):
    """连续时间区间的交并比，秒数不加帧索引的端点补偿。"""
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    return overlap / (max(a[1], b[1]) - min(a[0], b[0])) if overlap > 0 else 0.0


def match_events(events, truth, iou_threshold=0.3):
    """按类别匹配预测事件和真实事件，返回 TP/FP/FN 及匹配对。"""
    tp = fp = fn = 0
    pairs = []
    for cid in range(len(class_names())):
        ps = [e for e in events if e['class_id'] == cid]
        ts = [t for t in truth if t[0] == cid]
        cand = []
        for i, p in enumerate(ps):
            for j, t in enumerate(ts):
                iou = temporal_iou((p['start'], p['end']), (t[3], t[4]))
                if iou >= iou_threshold:
                    cand.append((iou, i, j))
        cand.sort(reverse=True)
        used_p, used_t = set(), set()
        for iou, i, j in cand:
            if i not in used_p and j not in used_t:
                used_p.add(i); used_t.add(j); tp += 1
                pairs.append((ps[i], ts[j], iou))
        fp += len(ps) - len(used_p)
        fn += len(ts) - len(used_t)
    return tp, fp, fn, pairs


def evaluate(ids, preds, gt, classifier, refiner, threshold=0.3, device='cuda'):
    total_tp = total_fp = total_fn = 0
    errors, start_errors, end_errors = [], [], []
    candidate_hits = candidate_total = 0
    for vid in ids:
        if vid not in preds or vid not in gt:
            continue
        truth = gt[vid]
        features = torch.load(Path(CACHE) / f'{vid}.pt', map_location='cpu', weights_only=False)
        truth_frames = intervals_to_frames(features['times'], truth)
        # 候选召回：只要任意候选与真实区间 IoU>=0.3 就算命中。
        props = proposals_from_pred(preds[vid])
        for _, ts, te, _, _ in truth_frames:
            candidate_total += 1
            if any(segment_iou((s, e), (ts, te)) >= 0.3 for s, e in props):
                candidate_hits += 1
        events = predict_video(vid, preds[vid], CACHE, classifier, refiner, threshold, device=device)
        tp, fp, fn, pairs = match_events(events, truth_frames)
        total_tp += tp; total_fp += fp; total_fn += fn
        for p, t, iou in pairs:
            se = abs(p['start'] - t[3])
            ee = abs(p['end'] - t[4])
            start_errors.append(se); end_errors.append(ee)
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
        'videos': len(ids), 'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
        'precision': round(100 * precision, 2), 'recall': round(100 * recall, 2),
        'f1': round(100 * f1, 2),
        'candidate_recall_iou03': round(100 * candidate_hits / max(1, candidate_total), 2),
        'matched_segments': len(errors),
        'boundary_error_seconds': stats(errors),
        'start_error_seconds': stats(start_errors),
        'end_error_seconds': stats(end_errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-ckpt', type=Path, default=V2_CKPT)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--refiner-epochs', type=int, default=15)
    parser.add_argument('--threshold', type=float, default=0.3)
    parser.add_argument('--limit-train', type=int)
    parser.add_argument('--limit-val', type=int)
    parser.add_argument('--limit-test', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    names, gt = load_class_intervals()
    complete = lambda v: (VIDEOS / f'{v}.mp4').exists() and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists()
    val_all = sorted(v for v in gt if v.startswith('video_validation_') and complete(v))
    test_ids = sorted(v for v in gt if v.startswith('video_test_') and complete(v))
    train_ids, val_ids = split_ids(val_all, 40)
    if args.limit_train:
        train_ids = train_ids[:args.limit_train]
    if args.limit_val:
        val_ids = val_ids[:args.limit_val]
    if args.limit_test:
        test_ids = test_ids[:args.limit_test]
    print(f'训练 {len(train_ids)} 段 | 验证 {len(val_ids)} 段 | 测试 {len(test_ids)} 段', flush=True)

    ckpt = torch.load(args.v2_ckpt, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = LocalizerV2(cfg.get('dim', 2048)).cuda()
    model.load_state_dict(ckpt['model'])
    preds = {}
    for group, ids in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
        print(f'生成 {group} 候选...', flush=True)
        p, _ = stitch_predictions_v2(model, ids, CACHE, cfg.get('window', 128), cfg.get('eval_stride', 16))
        preds.update(p)

    x, y, rx, offsets = build_training_data(train_ids, preds, CACHE, gt)
    print(f'候选训练样本 {len(x)}，正样本 {int((y.sum(1) > 0).sum())}，边界样本 {0 if rx is None else len(rx)}', flush=True)
    classifier = train_classifier(x, y, epochs=args.epochs)
    refiner = train_refiner(rx, offsets, epochs=args.refiner_epochs) if rx is not None else None

    # 在验证集上选择分类阈值。
    best = None
    for threshold in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6):
        result = evaluate(val_ids, preds, gt, classifier, refiner, threshold)
        print(f'val threshold {threshold}: P {result["precision"]} R {result["recall"]} F1 {result["f1"]} '
              f'err {result["boundary_error_seconds"].get("mean")}s', flush=True)
        key = (result['f1'], result['recall'])
        if best is None or key > best[0]:
            best = (key, threshold, result)
    threshold = best[1]
    print(f'选用阈值 {threshold}', flush=True)
    val_result = evaluate(val_ids, preds, gt, classifier, refiner, threshold)
    test_result = evaluate(test_ids, preds, gt, classifier, refiner, threshold)
    print('VAL', json.dumps(val_result, ensure_ascii=False), flush=True)
    print('TEST', json.dumps(test_result, ensure_ascii=False), flush=True)

    out = args.output or Path('runs/localization') / 'candidate-classifier-v1'
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'classifier': classifier.state_dict(), 'refiner': refiner.state_dict() if refiner else None,
                'threshold': threshold, 'classes': names}, out / 'best.pt')
    (out / 'results.json').write_text(json.dumps({
        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'threshold': threshold, 'val': val_result, 'test': test_result,
        'train_candidates': len(x), 'boundary_train': 0 if rx is None else len(rx),
    }, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{out}', flush=True)


if __name__ == '__main__':
    main()
