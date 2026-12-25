"""在 MultiTHUMOS 23 段测试视频上评估查询驱动的事件检索工具。

对比：
1. 通用粗定位（find_action_events(action=None)）：只检查时间区间重合；
2. 查询动作事件检索（find_action_events(action=类别)）：检查时间重合和动作类别。
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from video_tools import VideoToolbox

ANNOTATIONS = Path('data/MultiTHUMOS/multithumos/annotations')
VIDEOS = Path('data/MultiTHUMOS/videos')


def load_truth():
    by_video = defaultdict(list)
    for file in sorted(ANNOTATIONS.glob('*.txt')):
        action = file.stem
        for line in file.read_text(errors='ignore').splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if end > start:
                by_video[parts[0]].append((action, start, end))
    return by_video


def iou(a, b):
    start = max(a[0], b[0])
    end = min(a[1], b[1])
    inter = max(0.0, end - start)
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match(pred, truth, threshold):
    """贪心匹配，返回 TP/FP/FN。pred/truth 为 (start,end) 列表。"""
    used = set()
    tp = 0
    for p in pred:
        best = -1
        best_iou = threshold
        for j, t in enumerate(truth):
            if j in used:
                continue
            value = iou(p, t)
            if value >= best_iou:
                best_iou = value
                best = j
        if best >= 0:
            used.add(best)
            tp += 1
    fp = len(pred) - tp
    fn = len(truth) - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': round(100 * precision, 2),
        'recall': round(100 * recall, 2),
        'f1': round(100 * f1, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0, help='只评估前 N 个测试视频，0 表示全部')
    parser.add_argument('--threshold', type=float, default=0.6)
    parser.add_argument('--min-seconds', type=float, default=0.67)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('logs/event_eval.json'))
    args = parser.parse_args()

    truth_by_video = load_truth()
    files = sorted(p for p in VIDEOS.glob('video_test_*.mp4') if p.exists())
    if args.limit:
        files = files[:args.limit]
    box = VideoToolbox()
    supported = set(box.action_names())
    generic = {'pred': [], 'truth': []}
    query_rows = []
    query_tp = query_fp = query_fn = 0
    hits = {1: 0, 3: 0, 5: 0}
    query_count = 0
    latencies = []
    started = time.perf_counter()
    for index, video in enumerate(files, 1):
        truth = truth_by_video.get(video.stem, [])
        if not truth:
            continue
        # 通用粗定位：不限定动作，只评估时间区间。
        t0 = time.perf_counter()
        generic_result = box.find_action_events(
            str(video), action=None, threshold=args.threshold,
            min_seconds=args.min_seconds, max_segments=8, classify=False)
        latencies.append(time.perf_counter() - t0)
        generic_events = [(e['start'], e['end']) for e in generic_result.get('events', [])]
        generic['pred'].extend(generic_events)
        generic['truth'].extend((s, e) for _, s, e in truth)
        # 查询动作事件检索：只评估动作专家支持的类别。
        actions = sorted({a for a, _, _ in truth if a in supported})
        for action in actions:
            t0 = time.perf_counter()
            result = box.find_action_events(
                str(video), action=action, top_k=args.top_k,
                threshold=args.threshold, min_seconds=args.min_seconds, max_segments=8)
            latencies.append(time.perf_counter() - t0)
            events = result.get('events', [])
            truth_action = [(s, e) for a, s, e in truth if a == action]
            query_count += 1
            # 查询级别 hit@k：按目标动作置信度排序，取前 k 个事件判断是否命中任一真实区间。
            ranked = sorted(events, key=lambda e: e.get('query_confidence', e.get('confidence', 0)),
                            reverse=True)
            for k in (1, 3, 5):
                if any(iou((e['start'], e['end']), t) >= 0.3
                       for e in ranked[:k] for t in truth_action):
                    hits[k] += 1
            m = match([(e['start'], e['end']) for e in events], truth_action, 0.3)
            query_tp += m['tp']
            query_fp += m['fp']
            query_fn += m['fn']
            query_rows.append({
                'video': video.stem, 'action': action,
                'truth_intervals': len(truth_action), 'predicted_events': len(events),
                'hit_at_1': any(iou((e['start'], e['end']), t) >= 0.3
                                for e in ranked[:1] for t in truth_action),
                'hit_at_3': any(iou((e['start'], e['end']), t) >= 0.3
                                for e in ranked[:3] for t in truth_action),
                'precision': m['precision'], 'recall': m['recall'], 'f1': m['f1'],
            })
        if index % 5 == 0 or index == len(files):
            print(f'{index}/{len(files)} videos | queries={query_count} | '
                  f'elapsed={time.perf_counter() - started:.1f}s', flush=True)

    generic_metrics = match(generic['pred'], generic['truth'], 0.3)
    precision = query_tp / max(1, query_tp + query_fp)
    recall = query_tp / max(1, query_tp + query_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    query_metrics = {
        'queries': query_count,
        'hit_at_1': round(100 * hits[1] / max(1, query_count), 2),
        'hit_at_3': round(100 * hits[3] / max(1, query_count), 2),
        'hit_at_5': round(100 * hits[5] / max(1, query_count), 2),
        'precision': round(100 * precision, 2),
        'recall': round(100 * recall, 2),
        'f1': round(100 * f1, 2),
        'tp': query_tp, 'fp': query_fp, 'fn': query_fn,
    }
    baseline = None
    baseline_path = Path('logs/coarse_eval.json')
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
    result = {
        'videos': len(files),
        'threshold': args.threshold,
        'min_seconds': args.min_seconds,
        'top_k': args.top_k,
        'generic_temporal_iou_0.3': generic_metrics,
        'query_action_event': query_metrics,
        'baseline_coarse_eval': baseline,
        'avg_call_latency_ms': round(1000 * sum(latencies) / max(1, len(latencies)), 1),
        'elapsed_seconds': round(time.perf_counter() - started, 1),
        'queries': query_rows,
        'note': '查询指标只统计动作专家支持的 UCF101 类别；IoU 0.3 为粗粒度容差。',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'queries'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
