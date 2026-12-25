"""MultiTHUMOS 两阶段检测 v5：类别无关定位 + 动作专家多标签候选分类。

流程：
1. 加载微调后的 MultiTHUMOS 动作专家（65 类多标签）；
2. 加载在同类动作专家特征上训练的类别无关定位模型；
3. 用密集动作性、边界峰值对和多尺度滑窗生成高召回候选；
4. 每个候选抽 16 帧送动作专家，输出 65 类 sigmoid 概率；
5. 验证集校准每类阈值，每类 NMS，输出事件并评估。
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from experts import Expert
from localize import segment_iou
from localize_real import VIDEOS, load_intervals, split_ids
from localize_v2 import LocalizerV2, stitch_predictions_v2, decode_clean, refine_segments
from localize_v3 import class_names, load_class_intervals, intervals_to_frames, match_events, temporal_iou

FPS = 12
DEFAULT_LOCALIZER = Path('runs/localization/multithumos-v2-20261222-183202/best.pt')
DEFAULT_CACHE = Path('runs/localization/features_multithumos')


def complete_videos(ids):
    return [v for v in ids if (VIDEOS / f'{v}.mp4').exists()
            and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists()]


def _peaks(prob, threshold=0.2, distance=2):
    peaks = []
    for i in np.flatnonzero(prob >= threshold):
        lo, hi = max(0, i - distance), min(len(prob), i + distance + 1)
        if prob[i] == prob[lo:hi].max() and (not peaks or i - peaks[-1] > distance):
            peaks.append(int(i))
    return peaks


def generate_candidates(pred, times, max_candidates=80):
    """从类别无关定位输出生成高召回候选区间（帧索引）。"""
    n = len(times)
    action, start, end = pred[:, 0], pred[:, 1], pred[:, 2]
    so, eo = pred[:, 3], pred[:, 4]
    cands = []
    # 密集动作性，多阈值；同时保留原始区间和偏移精修区间。
    for threshold in (0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
        segs = decode_clean(action, threshold, min_len=2, gap=2)
        for s, e in segs:
            cands.append((s, e, float(action[s:e + 1].mean())))
            for rs, re in refine_segments([(s, e)], so, eo):
                if re > rs:
                    cands.append((rs, re, float(action[rs:re + 1].mean())))
    # 边界峰值对，保留重叠动作的不同起止组合。
    for threshold in (0.12, 0.2, 0.3):
        sp = sorted(_peaks(start, threshold, 2), key=lambda i: -start[i])[:25]
        ep = sorted(_peaks(end, threshold, 2), key=lambda i: -end[i])[:25]
        for s in sp:
            for e in ep:
                if 2 <= e - s <= min(n - 1, 600):
                    cands.append((s, e, float(action[s:e + 1].mean())))
    # 多尺度滑窗，每个尺度单独保留去重后的前 8 个，避免长窗挤掉短窗。
    for win in (12, 24, 48, 96, 192):
        if n < win:
            continue
        scale_cands = []
        for b in range(0, n - win + 1, 6):
            score = float(action[b:b + win].mean())
            if score >= 0.08:
                scale_cands.append((b, b + win - 1, score))
        scale_cands.sort(key=lambda x: -x[2])
        chosen = []
        for b, e, score in scale_cands:
            if any(segment_iou((b, e), (a, d)) >= 0.5 for a, d, _ in chosen):
                continue
            chosen.append((b, e, score))
            if len(chosen) >= 8:
                break
        cands.extend(chosen)
    cands.sort(key=lambda x: -x[2])
    unique = []
    for s, e, score in cands:
        if e - s < 2:
            continue
        if any(segment_iou((s, e), (a, b)) >= 0.8 for a, b, _ in unique):
            continue
        unique.append((s, e, score))
        if len(unique) >= max_candidates:
            break
    return [(s, e) for s, e, _ in unique]


def candidate_recall(candidates_by_vid, truth_by_vid, iou=0.3):
    hit = total = 0
    for vid, truth in truth_by_vid.items():
        cands = candidates_by_vid.get(vid, [])
        for _, s, e, _, _ in truth:
            total += 1
            if any(segment_iou((s, e), (a, b)) >= iou for a, b in cands):
                hit += 1
    return 100.0 * hit / max(1, total)


def extract_candidate_frames(video_path, candidates, times, frames=16, size=224):
    """一次顺序解码视频，提取所有候选的 16 帧。"""
    cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        cap.release()
        return None
    needed = defaultdict(list)
    for ci, (s, e) in enumerate(candidates):
        start = float(times[min(max(s, 0), len(times) - 1)])
        end = float(times[min(max(e, s), len(times) - 1)])
        if end <= start:
            end = start + 1.0 / FPS
        stamps = np.linspace(start, end, frames)
        idxs = np.clip(np.floor(stamps * fps).astype(int), 0, count - 1)
        for slot, frame in enumerate(idxs):
            needed[int(frame)].append((ci, slot))
    array = np.zeros((len(candidates), frames, size, size, 3), dtype=np.uint8)
    last = max(needed) if needed else -1
    pos = 0
    while pos <= last:
        if not cap.grab():
            break
        if pos in needed:
            ok, image = cap.retrieve()
            if ok:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                for ci, slot in needed[pos]:
                    array[ci, slot] = image
        pos += 1
    cap.release()
    return array


def classify_frames(model, frames, batch=16):
    probs = []
    with torch.inference_mode():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i:i + batch]).cuda(non_blocking=True).float()
            x = x.permute(0, 1, 4, 2, 3)
            x = (x - model.mean) / model.std
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            probs.append(logits.float().sigmoid().cpu())
    return torch.cat(probs).numpy() if probs else np.zeros((0, 65), dtype=np.float32)


def calibrate_thresholds(scores, labels):
    thresholds = {}
    for c in range(labels.shape[1]):
        y = labels[:, c] > 0.5
        if y.sum() < 2:
            thresholds[c] = 0.5
            continue
        s = scores[:, c]
        best = (0.5, -1.0)
        for t in np.arange(0.05, 0.91, 0.05):
            pred = s >= t
            tp = float((pred & y).sum())
            fp = float((pred & ~y).sum())
            fn = float((~pred & y).sum())
            f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
            if f1 > best[1]:
                best = (round(float(t), 2), f1)
        thresholds[c] = best[0]
    return thresholds


def decode_events(candidates, scores, thresholds, times, iou_nms=0.3, max_per_class=5):
    events = []
    for ci, (s, e) in enumerate(candidates):
        start = float(times[s])
        end = float(times[e])
        for cid, prob in enumerate(scores[ci]):
            if prob >= thresholds.get(cid, 0.5):
                events.append({'class_id': cid, 'start': start, 'end': end,
                               'score': float(prob), 'candidate': ci})
    kept = []
    for cid in sorted({ev['class_id'] for ev in events}):
        items = sorted([ev for ev in events if ev['class_id'] == cid], key=lambda x: -x['score'])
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


def evaluate_events(events_by_vid, truth_by_vid, iou=0.3):
    tp = fp = fn = 0
    errors, starts, ends = [], [], []
    for vid, events in events_by_vid.items():
        truth = truth_by_vid.get(vid, [])
        t, f, n, pairs = match_events(events, truth, iou)
        tp += t; fp += f; fn += n
        for p, tr, _ in pairs:
            se = abs(p['start'] - tr[3])
            ee = abs(p['end'] - tr[4])
            starts.append(se); ends.append(ee); errors.append((se + ee) / 2)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    def stats(values):
        if not values:
            return {}
        a = np.asarray(values)
        return {'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
                'p75': round(float(np.percentile(a, 75)), 3),
                'p90': round(float(np.percentile(a, 90)), 3),
                'within_1s': round(100 * float((a <= 1).mean()), 2),
                'within_2s': round(100 * float((a <= 2).mean()), 2),
                'max': round(float(a.max()), 3)}
    return {'tp': tp, 'fp': fp, 'fn': fn,
            'precision': round(100 * precision, 2), 'recall': round(100 * recall, 2),
            'f1': round(100 * f1, 2),
            'matched_segments': len(errors),
            'boundary_error_seconds': stats(errors),
            'start_error_seconds': stats(starts),
            'end_error_seconds': stats(ends)}


def collect_split(ids, preds, store, gt, action_model, args, include_gt=False):
    """生成候选、提取 RGB 帧、动作专家分类。返回候选、概率、真值。"""
    candidates_by_vid = {}
    probs_by_vid = {}
    truth_by_vid = {}
    for vi, vid in enumerate(ids, 1):
        if vid not in preds or vid not in store:
            continue
        times = store[vid]['times']
        pred = preds[vid]
        cands = generate_candidates(pred, times, args.max_candidates)
        truth = intervals_to_frames(times, gt.get(vid, []))
        truth_by_vid[vid] = truth
        # 校准用：把真实区间也加入候选，保证每类有正样本。
        cand_all = list(cands)
        if include_gt:
            existing = set(cands)
            for _, s, e, _, _ in truth:
                if (s, e) not in existing:
                    cand_all.append((s, e))
        frames = extract_candidate_frames(VIDEOS / f'{vid}.mp4', cand_all, times,
                                          frames=args.frames, size=args.size)
        if frames is None:
            continue
        probs = classify_frames(action_model, frames, args.batch)
        candidates_by_vid[vid] = cands
        probs_by_vid[vid] = (cand_all, probs)
        if vi % 5 == 0 or vi == len(ids):
            print(f'候选分类 {vi}/{len(ids)}: {vid} | 候选 {len(cands)}', flush=True)
    return candidates_by_vid, probs_by_vid, truth_by_vid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action-ckpt', type=Path, required=True)
    p.add_argument('--localizer-ckpt', type=Path, default=DEFAULT_LOCALIZER)
    p.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE)
    p.add_argument('--output', type=Path)
    p.add_argument('--max-candidates', type=int, default=80)
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--limit-val', type=int)
    p.add_argument('--limit-test', type=int)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    names, gt = load_class_intervals()
    validation = complete_videos(sorted(v for v in gt if v.startswith('video_validation_')))
    test = complete_videos(sorted(v for v in gt if v.startswith('video_test_')))
    train_ids, val_ids = split_ids(validation, 40)
    if args.limit_val:
        val_ids = val_ids[:args.limit_val]
    if args.limit_test:
        test = test[:args.limit_test]
    if args.smoke:
        val_ids, test = val_ids[:3], test[:3]
    print(f'验证 {len(val_ids)} 段 | 测试 {len(test)} 段', flush=True)

    # 加载动作专家。
    action_ckpt = torch.load(args.action_ckpt, map_location='cpu', weights_only=True)
    action_cfg = action_ckpt['config']
    action_model = Expert('action', len(action_ckpt['names']), frames=action_cfg.get('frames', 16),
                          weights=None, head_mlp=action_cfg.get('head_mlp', False))
    action_model.load_state_dict(action_ckpt['model'])
    action_model.cuda().eval()
    # 加载定位模型。
    loc_ckpt = torch.load(args.localizer_ckpt, map_location='cpu', weights_only=True)
    loc_cfg = loc_ckpt['config']
    localizer = LocalizerV2(loc_cfg.get('dim', 2048)).cuda().eval()
    localizer.load_state_dict(loc_ckpt['model'])

    store = {}
    for vid in set(val_ids + test):
        path = Path(args.cache_dir) / f'{vid}.pt'
        if path.exists():
            data = torch.load(path, map_location='cpu', weights_only=False)
            store[vid] = data
    val_pred, val_truth = stitch_predictions_v2(localizer, val_ids, args.cache_dir,
                                                loc_cfg.get('window', 128), loc_cfg.get('eval_stride', 16))
    test_pred, test_truth = stitch_predictions_v2(localizer, test, args.cache_dir,
                                                  loc_cfg.get('window', 128), loc_cfg.get('eval_stride', 16))
    # 候选召回。
    val_cands = {vid: generate_candidates(val_pred[vid], store[vid]['times'], args.max_candidates)
                 for vid in val_ids if vid in val_pred and vid in store}
    test_cands = {vid: generate_candidates(test_pred[vid], store[vid]['times'], args.max_candidates)
                  for vid in test if vid in test_pred and vid in store}
    val_truth_by_vid = {vid: intervals_to_frames(store[vid]['times'], gt.get(vid, []))
                        for vid in val_ids if vid in store}
    test_truth_by_vid = {vid: intervals_to_frames(store[vid]['times'], gt.get(vid, []))
                         for vid in test if vid in store}
    print(f'候选召回 val@0.3 {candidate_recall(val_cands, val_truth_by_vid, 0.3):.2f}% '
          f'val@0.5 {candidate_recall(val_cands, val_truth_by_vid, 0.5):.2f}%', flush=True)

    # 验证集：候选 + 真实区间用于阈值校准。
    vc, vp, vt = collect_split(val_ids, val_pred, store, gt, action_model, args, include_gt=True)
    # 构造校准标签。
    scores_list, labels_list = [], []
    for vid, (cand_all, probs) in vp.items():
        truth = vt.get(vid, [])
        for ci, (s, e) in enumerate(cand_all):
            y = np.zeros(len(names), dtype=np.float32)
            for cid, ts, te, _, _ in truth:
                if segment_iou((s, e), (ts, te)) >= 0.3:
                    y[cid] = 1.0
            scores_list.append(probs[ci])
            labels_list.append(y)
    if not scores_list:
        raise ValueError('验证集没有候选')
    scores = np.stack(scores_list)
    labels = np.stack(labels_list)
    thresholds = calibrate_thresholds(scores, labels)
    print('阈值校准完成，平均阈值 %.3f' % (sum(thresholds.values()) / len(thresholds)), flush=True)

    def events_from_split(cand_map, prob_map, truth_map, thr):
        events = {}
        for vid in cand_map:
            cands = cand_map[vid]
            cand_all, probs = prob_map.get(vid, ([], np.zeros((0, len(names)))))
            # 只使用真实候选（排除校准附加的真实区间）。
            probs_eval = probs[:len(cands)] if len(probs) >= len(cands) else probs
            events[vid] = decode_events(cands, probs_eval, thr, times=store[vid]['times'])
        return events

    val_events = events_from_split(val_cands, vp, val_truth_by_vid, thresholds)
    val_res03 = evaluate_events(val_events, val_truth_by_vid, 0.3)
    val_res05 = evaluate_events(val_events, val_truth_by_vid, 0.5)
    print('VAL 0.3', json.dumps(val_res03, ensure_ascii=False), flush=True)
    print('VAL 0.5', json.dumps(val_res05, ensure_ascii=False), flush=True)

    tc, tp, tt = collect_split(test, test_pred, store, gt, action_model, args, include_gt=False)
    test_events = events_from_split(test_cands, tp, test_truth_by_vid, thresholds)
    test_res03 = evaluate_events(test_events, test_truth_by_vid, 0.3)
    test_res05 = evaluate_events(test_events, test_truth_by_vid, 0.5)
    print('TEST 0.3', json.dumps(test_res03, ensure_ascii=False), flush=True)
    print('TEST 0.5', json.dumps(test_res05, ensure_ascii=False), flush=True)

    out = args.output or Path('runs/localization') / 'localize-v5'
    out.mkdir(parents=True, exist_ok=True)
    results = {
        'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'thresholds': thresholds,
        'candidate_recall': {
            'val_03': round(candidate_recall(val_cands, val_truth_by_vid, 0.3), 2),
            'val_05': round(candidate_recall(val_cands, val_truth_by_vid, 0.5), 2),
            'test_03': round(candidate_recall(test_cands, test_truth_by_vid, 0.3), 2),
            'test_05': round(candidate_recall(test_cands, test_truth_by_vid, 0.5), 2),
        },
        'val': {'iou03': val_res03, 'iou05': val_res05},
        'test': {'iou03': test_res03, 'iou05': test_res05},
    }
    (out / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{out}/results.json', flush=True)


if __name__ == '__main__':
    main()
