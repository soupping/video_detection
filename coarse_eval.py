"""在 MultiTHUMOS 23 段测试视频上评估粗时间定位（放宽 IoU 容差）。

运行：pixi run coarse-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from localize import TemporalLocalizer, decode_segments, segment_iou
from localize_real import load_intervals

CACHE = Path('runs/localization/features_multithumos')
CHECKPOINT = Path('runs/localization/multithumos-real-20261221-223832/best.pt')
VIDEOS = Path('data/MultiTHUMOS/videos')


def predict_video(model, features, window, stride):
    n = len(features)
    starts = list(range(0, max(1, n - window + 1), stride))
    if not starts or starts[-1] + window < n:
        starts.append(max(0, n - window))
    acc = torch.zeros(n, 3)
    count = torch.zeros(n, 1)
    with torch.inference_mode():
        for i in range(0, len(starts), 16):
            chunks, spans = [], []
            for s in starts[i:i + 16]:
                e = min(s + window, n)
                chunk = torch.zeros(window, features.size(1))
                chunk[:e - s] = features[s:e].float()
                chunks.append(chunk)
                spans.append((s, e))
            probs = model(torch.stack(chunks).cuda()).float().sigmoid().cpu()
            for p, (s, e) in zip(probs, spans):
                acc[s:e] += p[:e - s]
                count[s:e] += 1
    return (acc / count.clamp_min(1)).numpy()


def segment_metrics(preds, truth, threshold=0.6, min_len=8, iou_threshold=0.3):
    tp = fp = fn = 0
    for vid, prob in preds.items():
        ps = decode_segments(prob[:, 0], threshold, min_len)
        ts = decode_segments(truth[vid][0], 0.5, 2)
        used = set()
        for t in ts:
            hit = False
            for j, p in enumerate(ps):
                if j not in used and segment_iou(t, p) >= iou_threshold:
                    used.add(j)
                    hit = True
                    break
            if hit:
                tp += 1
            else:
                fn += 1
        fp += len(ps) - len(used)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {'precision': round(100 * precision, 2), 'recall': round(100 * recall, 2),
            'f1': round(100 * f1, 2), 'tp': tp, 'fp': fp, 'fn': fn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('logs/coarse_eval.json'))
    args = parser.parse_args()
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = TemporalLocalizer(cfg.get('dim', 2048)).cuda().eval()
    model.load_state_dict(ckpt['model'])
    annotations = load_intervals()
    complete = lambda v: (VIDEOS / f'{v}.mp4').exists() and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists()
    test_ids = sorted(v for v in annotations if v.startswith('video_test_') and complete(v))
    preds, truth = {}, {}
    for vid in test_ids:
        path = CACHE / f'{vid}.pt'
        if not path.exists():
            continue
        data = torch.load(path, map_location='cpu', weights_only=False)
        features = data['features']
        preds[vid] = predict_video(model, features, cfg['window'], cfg['eval_stride'])
        truth[vid] = (data['action'], data['start'], data['end'])
    # 帧级指标
    tp = fp = fn = 0
    for vid in preds:
        p = preds[vid][:, 0] > 0.5
        t = truth[vid][0] > 0.5
        tp += int((p & t).sum())
        fp += int((p & ~t).sum())
        fn += int((~p & t).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    result = {
        'test_videos': len(preds),
        'frame': {'precision': round(100 * precision, 2), 'recall': round(100 * recall, 2),
                  'f1': round(100 * 2 * precision * recall / max(1e-9, precision + recall), 2)},
        'segment_iou_0.5': segment_metrics(preds, truth, 0.6, 8, 0.5),
        'segment_iou_0.3': segment_metrics(preds, truth, 0.6, 8, 0.3),
        'note': '粗时间定位边界为近似值；IoU 0.3 作为粗粒度容差指标。',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
