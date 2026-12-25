"""真实 MultiTHUMOS 视频上的时序定位续训。

特征来自冻结的动作专家骨干（12 FPS、关闭 TSM），只训练动作性/边界时序头。
训练集：validation 中 160 段；验证集：validation 中 40 段；泛化测试：已下载的 23 段 test。
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from localize import (FeatureExtractor, TemporalLocalizer, collate_sequences,
                      sequence_loss, decode_segments, segment_iou)
from network import TemporalShift

ANNOTATIONS = Path('data/MultiTHUMOS/multithumos/annotations')
VIDEOS = Path('data/MultiTHUMOS/videos')
CACHE = Path('runs/localization/features_multithumos')
ACTION_CKPT = Path('runs/experts/full-20261219-154014/action/best.pt')
INIT_CKPT = Path('runs/localization/localizer-full/best.pt')


def load_intervals():
    intervals = {}
    for file in sorted(ANNOTATIONS.glob('*.txt')):
        for line in file.read_text(errors='ignore').splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if end > start:
                intervals.setdefault(parts[0], []).append((start, end))
    return intervals


def make_labels(times, intervals):
    action = np.zeros(len(times), dtype=np.float32)
    start = np.zeros(len(times), dtype=np.float32)
    end = np.zeros(len(times), dtype=np.float32)
    for begin, finish in intervals:
        idx = np.flatnonzero((times >= begin) & (times < finish))
        if len(idx) == 0:
            continue
        action[idx] = 1.0
        start[idx[0]] = 1.0
        end[idx[-1]] = 1.0
    return action, start, end


def read_features(path, extractor, fps=12, size=224, chunk=16):
    """按目标帧率顺序读取完整视频并提取逐帧特征。"""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            return None
        native = cap.get(cv2.CAP_PROP_FPS) or 30.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            return None
        wanted = np.floor(np.arange(int(count / native * fps)) * native / fps).astype(int)
        wanted_set = set(wanted.tolist())
        frames, times, features = [], [], []
        pos = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if pos in wanted_set:
                times.append(pos / native)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                frames.append(torch.from_numpy(image).permute(2, 0, 1))
                if len(frames) == chunk:
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        features.append(extractor(torch.stack(frames).cuda()).half().cpu())
                    frames = []
            pos += 1
        if frames:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                features.append(extractor(torch.stack(frames).cuda()).half().cpu())
        if not features:
            return None
        return torch.cat(features), np.asarray(times, dtype=np.float32)
    finally:
        cap.release()


def prepare_features(ids, extractor, args):
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    intervals = load_intervals()
    for index, vid in enumerate(ids, 1):
        path = cache / f'{vid}.pt'
        if path.exists() and not args.refresh_features:
            continue
        video = VIDEOS / f'{vid}.mp4'
        if not video.exists() or Path(str(video) + '.aria2').exists():
            print(f'跳过缺失/未完成视频 {vid}', flush=True)
            continue
        result = read_features(video, extractor, args.target_fps, args.size)
        if result is None:
            print(f'解码失败 {vid}', flush=True)
            continue
        features, times = result
        action, start, end = make_labels(times, intervals.get(vid, []))
        torch.save({'features': features, 'times': times, 'action': action,
                    'start': start, 'end': end}, path)
        if index % 10 == 0 or index == len(ids):
            print(f'特征提取 {index}/{len(ids)}: {vid} | {len(features)} 帧', flush=True)


class WindowDataset(Dataset):
    def __init__(self, ids, cache, window=128, stride=64, soft_boundary=0.0):
        self.cache = Path(cache)
        self.window = window
        self.soft_boundary = soft_boundary
        self._loaded = {}
        self.samples = []
        for vid in ids:
            path = self.cache / f'{vid}.pt'
            if not path.exists():
                continue
            data = torch.load(path, map_location='cpu', weights_only=False)
            n = len(data['features'])
            for begin in range(0, max(1, n - window + 1), stride):
                self.samples.append((vid, begin, min(begin + window, n)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        vid, begin, finish = self.samples[index]
        if vid not in self._loaded:
            self._loaded[vid] = torch.load(self.cache / f'{vid}.pt', map_location='cpu', weights_only=False)
        data = self._loaded[vid]
        x = data['features'][begin:finish].float()
        n = len(x)
        mask = torch.zeros(self.window, dtype=torch.bool)
        mask[:n] = True
        action = torch.zeros(self.window); action[:n] = torch.from_numpy(data['action'][begin:finish])
        start = torch.zeros(self.window); start[:n] = torch.from_numpy(data['start'][begin:finish])
        end = torch.zeros(self.window); end[:n] = torch.from_numpy(data['end'][begin:finish])
        if self.soft_boundary > 0:
            # 边界目标向相邻帧软化，评估时仍按 >0.5 取精确边界帧。
            for target in (start, end):
                for i in torch.nonzero(target[:n] > 0.5, as_tuple=False).flatten().tolist():
                    if i > 0:
                        target[i - 1] = max(float(target[i - 1]), self.soft_boundary)
                    if i + 1 < n:
                        target[i + 1] = max(float(target[i + 1]), self.soft_boundary)
        if n < self.window:
            pad = self.window - n
            x = torch.cat([x, x.new_zeros(pad, x.size(1))])
        return x, action, start, end, mask


def split_ids(ids, n_val=40):
    rng = random.Random(42)
    val = set(rng.sample(sorted(ids), n_val))
    return [x for x in sorted(ids) if x not in val], sorted(val)


def stitch_predictions(model, ids, cache, window, stride, device='cuda', batch=32):
    """按重叠窗口推理并平均，拼出整段视频的逐帧概率。"""
    model.eval()
    predictions, truth = {}, {}
    with torch.inference_mode():
        for vid in ids:
            path = Path(cache) / f'{vid}.pt'
            if not path.exists():
                continue
            data = torch.load(path, map_location='cpu', weights_only=False)
            features = data['features'].float()
            n = len(features)
            acc = torch.zeros(n, 3)
            count = torch.zeros(n, 1)
            begins = list(range(0, max(1, n - window + 1), stride))
            for start in range(0, len(begins), batch):
                chunks, spans = [], []
                for begin in begins[start:start + batch]:
                    end = min(begin + window, n)
                    chunk = torch.zeros(window, features.size(1))
                    chunk[:end - begin] = features[begin:end]
                    chunks.append(chunk); spans.append((begin, end))
                probs = model(torch.stack(chunks).to(device)).float().sigmoid().cpu()
                for p, (begin, end) in zip(probs, spans):
                    acc[begin:end] += p[:end - begin]; count[begin:end] += 1
            predictions[vid] = (acc / count).numpy()
            truth[vid] = (data['action'], data['start'], data['end'])
    return predictions, truth


def peak_indices(prob, threshold=0.2, distance=2):
    """边界概率取局部峰值，避免一段平台被重复计为多个边界。"""
    peaks = []
    for i in np.flatnonzero(prob >= threshold):
        lo, hi = max(0, i - distance), min(len(prob), i + distance + 1)
        if prob[i] == prob[lo:hi].max() and (not peaks or i - peaks[-1] > distance):
            peaks.append(int(i))
    return peaks


def boundary_prf(preds, truths, threshold=0.2, distance=2, tol=2):
    tp = fp = fn = 0
    for vid in preds:
        for channel in (1, 2):
            peaks = peak_indices(preds[vid][:, channel], threshold, distance)
            true = np.flatnonzero(truths[vid][channel] > 0.5)
            used = set()
            for i in peaks:
                for j, y in enumerate(true):
                    if j not in used and abs(i - int(y)) <= tol:
                        used.add(j); tp += 1; break
            fp += len(peaks) - len(used); fn += len(true) - len(used)
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return (round(100 * precision, 2), round(100 * recall, 2),
            round(100 * 2 * precision * recall / max(1e-9, precision + recall), 2))


def decode_clean(prob, threshold=0.6, min_len=4, gap=0):
    segments = decode_segments(prob, threshold, min_len)
    if gap:
        merged = []
        for begin, end in segments:
            if merged and begin - merged[-1][1] - 1 <= gap:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((begin, end))
        segments = merged
    return segments


def segment_prf(preds, truths, threshold=0.6, min_len=4, gap=0):
    tp = fp = fn = 0
    for vid in preds:
        ps = decode_clean(preds[vid][:, 0], threshold, min_len, gap)
        ts = decode_segments(truths[vid][0], 0.5, 2)
        used = set()
        for t in ts:
            hit = False
            for j, p in enumerate(ps):
                if j not in used and segment_iou(t, p) >= 0.5:
                    used.add(j); hit = True; break
            if hit: tp += 1
            else: fn += 1
        fp += len(ps) - len(used)
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return round(100 * precision, 2), round(100 * recall, 2)


def frame_prf(preds, truths):
    tp = fp = fn = 0
    for vid in preds:
        p = preds[vid][:, 0] > 0.5; t = truths[vid][0] > 0.5
        tp += int((p & t).sum()); fp += int((p & ~t).sum()); fn += int((~p & t).sum())
    precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
    return (round(100 * precision, 2), round(100 * recall, 2),
            round(100 * 2 * precision * recall / max(1e-9, precision + recall), 2))


def evaluate_full(model, ids, cache, args):
    preds, truth = stitch_predictions(model, ids, cache, args.window, args.eval_stride)
    fp, fr, ff = frame_prf(preds, truth)
    bp, br, bf = boundary_prf(preds, truth, 0.2, 2, 2)
    sp, sr = segment_prf(preds, truth, 0.6, 4, 0)
    return {'frame_precision': fp, 'frame_recall': fr, 'frame_f1': ff,
            'boundary_precision': bp, 'boundary_recall': br, 'boundary_f1': bf,
            'segment_precision': sp, 'segment_recall': sr}


def tune_postprocess(preds, truth):
    best_seg = None
    for threshold in (0.4, 0.5, 0.6, 0.7):
        for min_len in (2, 4, 8):
            for gap in (0, 2, 4):
                p, r = segment_prf(preds, truth, threshold, min_len, gap)
                f = 2 * p * r / max(1e-9, p + r)
                if best_seg is None or f > best_seg[0]:
                    best_seg = (f, threshold, min_len, gap)
    best_bnd = None
    for threshold in (0.1, 0.15, 0.2, 0.3):
        for distance in (2, 3, 4):
            p, r, f = boundary_prf(preds, truth, threshold, distance, 2)
            if best_bnd is None or f > best_bnd[0]:
                best_bnd = (f, threshold, distance)
    return {'segment_threshold': best_seg[1], 'segment_min_len': best_seg[2],
            'segment_gap': best_seg[3], 'boundary_threshold': best_bnd[1],
            'boundary_distance': best_bnd[2], 'boundary_tolerance': 2}


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用')
    intervals = load_intervals()
    complete = lambda v: (VIDEOS / f'{v}.mp4').exists() and not Path(str(VIDEOS / f'{v}.mp4') + '.aria2').exists()
    validation = sorted(v for v in intervals if v.startswith('video_validation_') and complete(v))
    test = sorted(v for v in intervals if v.startswith('video_test_') and complete(v))
    train_ids, val_ids = split_ids(validation)
    print(f'训练 {len(train_ids)} 段 | 验证 {len(val_ids)} 段 | 泛化测试 {len(test)} 段', flush=True)
    if len(train_ids) < 10 or len(val_ids) < 10:
        raise SystemExit('完整视频不足，无法划分训练/验证集')
    extractor = FeatureExtractor(ACTION_CKPT, args.size).cuda().eval()
    prepare_features(train_ids + val_ids + test, extractor, args)
    del extractor
    torch.cuda.empty_cache()

    cache = Path(args.cache_dir)
    train_data = WindowDataset(train_ids, cache, args.window, args.stride,
                               soft_boundary=args.boundary_soft)
    print(f'窗口数：训练 {len(train_data)}，验证视频 {len(val_ids)}，测试视频 {len(test)}', flush=True)
    if not len(train_data):
        raise SystemExit('没有可用训练窗口')

    directory = args.output or Path('runs/localization') / f'multithumos-real-{datetime.now():%Y%m%d-%H%M%S}'
    directory.mkdir(parents=True, exist_ok=False)
    model = TemporalLocalizer(args.dim).cuda()
    if args.init and Path(args.init).exists():
        ckpt = torch.load(args.init, map_location='cpu', weights_only=True)
        model.load_state_dict(ckpt['model'], strict=True)
        print(f'续训起点：{args.init} (epoch {ckpt.get("epoch")})', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True,
                              collate_fn=collate_sequences, num_workers=0)
    path = directory / 'best.pt'
    best = -1.0
    with SummaryWriter(directory) as writer:
        writer.add_text('config', str(vars(args)))
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0; batches = 0
            for x, action, start, end, mask in train_loader:
                x, action, start, end, mask = (t.cuda() for t in (x, action, start, end, mask))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x)
                    loss = sequence_loss(logits.float(), action, start, end, mask,
                                         args.boundary_weight, args.boundary_pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.detach()); batches += 1
            train_loss = total_loss / max(1, batches)
            val = evaluate_full(model, val_ids, cache, args)
            score = val['frame_f1'] + val['boundary_f1'] + val['segment_recall']
            writer.add_scalar('train/loss', train_loss, epoch)
            for key in ('frame_f1', 'boundary_f1', 'segment_recall', 'segment_precision'):
                writer.add_scalar(f'val/{key}', val[key], epoch)
            if score > best:
                best = score
                config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                torch.save({'model': model.state_dict(), 'config': config,
                            'epoch': epoch, 'val': val}, path)
            print(f'{epoch:02}/{args.epochs} | loss {train_loss:.4f} | '
                  f'val frameF1 {val["frame_f1"]}% | boundaryF1 {val["boundary_f1"]}% | '
                  f'segP {val["segment_precision"]}% segR {val["segment_recall"]}%', flush=True)
            schedule.step()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    val_pred, val_truth = stitch_predictions(model, val_ids, cache, args.window, args.eval_stride)
    test_pred, test_truth = stitch_predictions(model, test, cache, args.window, args.eval_stride)
    tune = tune_postprocess(val_pred, val_truth)
    results = {'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               'train_videos': len(train_ids), 'val_videos': len(val_ids), 'test_videos': len(test),
               'epoch': torch.load(path, map_location='cpu', weights_only=True)['epoch'],
               'postprocess': tune}
    for name, preds, truth in [('val', val_pred, val_truth), ('test', test_pred, test_truth)]:
        fp, fr, ff = frame_prf(preds, truth)
        bp, br, bf = boundary_prf(preds, truth, tune['boundary_threshold'],
                                  tune['boundary_distance'], tune['boundary_tolerance'])
        sp, sr = segment_prf(preds, truth, tune['segment_threshold'],
                             tune['segment_min_len'], tune['segment_gap'])
        results[name] = {'frame_precision': fp, 'frame_recall': fr, 'frame_f1': ff,
                         'boundary_precision': bp, 'boundary_recall': br, 'boundary_f1': bf,
                         'segment_precision': sp, 'segment_recall': sr}
        print(f'{name} | {results[name]}', flush=True)
    (directory / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'完成：{directory}/best.pt', flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=224)
    parser.add_argument('--target-fps', type=int, default=12)
    parser.add_argument('--window', type=int, default=128)
    parser.add_argument('--stride', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--eval-stride', type=int, default=32)
    parser.add_argument('--boundary-weight', type=float, default=2.0)
    parser.add_argument('--boundary-pos-weight', type=float, default=10.0)
    parser.add_argument('--boundary-soft', type=float, default=0.5)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--dim', type=int, default=2048)
    parser.add_argument('--init', type=Path, default=INIT_CKPT)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--refresh-features', action='store_true')
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def main():
    args = arguments()
    cv2.setNumThreads(1)
    torch.manual_seed(42); random.seed(42); np.random.seed(42)
    train(args)


if __name__ == '__main__':
    main()
