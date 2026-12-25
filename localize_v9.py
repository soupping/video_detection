"""pixi run python -u localize_v9.py：固定 V7-B，比较 TSM 步长 16 和 8。"""
import json
from argparse import Namespace
from datetime import datetime
from itertools import islice

import cv2
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import localize_v4 as v4
import localize_v6 as v6
import localize_v7 as v7
from localize import FeatureExtractor
from localize_real import VIDEOS
from network import TemporalShift

MODES = ('B-tsm16', 'C-tsm8')


def _frames(video, times):
    """按旧缓存时间戳还原原视频帧号，不改变标注对齐。"""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pos = -1
        for index in np.rint(times * fps).astype(int):
            while pos < index:
                if not cap.grab():
                    raise RuntimeError(f'{video} 无法读取帧 {index}')
                pos += 1
            ok, image = cap.retrieve()
            if not ok:
                raise RuntimeError(f'{video} 无法解码帧 {index}')
            image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            yield torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    finally:
        cap.release()


def _clips(frames, count):
    # 每 8 帧前进一步；偶数窗口同时供步长 16 的实验复用。
    buf = []
    for start in range(0, count, 8):
        buf.extend(islice(frames, 16 - len(buf)))
        if len(buf) != min(16, count - start):
            raise ValueError('帧数与时间轴不符')
        yield torch.stack(buf + [buf[-1]] * (16 - len(buf)))
        buf = buf[8:]
        if start + 12 >= count and start % 16 == 0:
            break


@torch.inference_mode()
def _extract(extractor, frames, count, device='cuda'):
    clips = _clips(frames, count)
    outputs = [torch.empty(count, 2048, dtype=torch.float16) for _ in MODES]
    start = 0
    while batch := list(islice(clips, 4)):
        x = torch.cat(batch).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            features = extractor(x).unflatten(0, (-1, 16)).half().cpu()
        for block in features:
            if start % 16 == 0:
                n = min(16, count - start)
                outputs[0][start:start+n] = block[:n]
            # 第一组保留前 12 帧；此后只取中间 8 帧，尾部复制末帧补齐。
            left = 4 if start else 0
            right = min(12, count - start)
            if right > left:
                outputs[1][start+left:start+right] = block[left:right]
            start += 8
    return outputs


def _prepare(ids, folders):
    extractor = FeatureExtractor(v7.EXPERT).cuda().eval()
    shifts = [m for m in extractor.backbone.modules() if isinstance(m, TemporalShift)]
    if not shifts or any(m.frames != 16 for m in shifts):
        raise ValueError('需要 16 帧 TSM 权重')
    for m in shifts:
        m.enabled = True
    for folder in folders:
        folder.mkdir(exist_ok=True)
    print(f'TSM 开启 {len(shifts)} 层 | {len(ids)} 段视频', flush=True)
    for index, vid in enumerate(ids, 1):
        paths = [folder / f'{vid}.pt' for folder in folders]
        if all(p.exists() for p in paths):
            continue
        old = torch.load(v6.MT / f'{vid}.pt', map_location='cpu', weights_only=False)
        times = np.asarray(old['times'], dtype=np.float64)
        frames = _frames(VIDEOS / f'{vid}.mp4', times)
        try:
            outputs = _extract(extractor, frames, len(times))
        finally:
            frames.close()
        for path, features in zip(paths, outputs):
            if features.shape != old['features'].shape or not torch.isfinite(features).all():
                raise ValueError(f'{vid} 特征异常')
            tmp = path.with_suffix('.tmp')
            torch.save(dict(features=features, times=old['times']), tmp)
            tmp.replace(path)
        if index == 1 or index % 10 == 0 or index == len(ids):
            print(f'特征 {index}/{len(ids)} | {vid} | {len(times)} 帧', flush=True)


def _train(folder, out, split, args, alpha):
    names, gt = v4.load_class_intervals()
    ids, val = split['train'], split['val']
    store = v6.Store(names, gt, ids + val, folder)
    torch.manual_seed(args.seed)
    out.mkdir()
    print('开始', out, flush=True)
    window = v4.train_window(*v4.build_window_data(ids, store, names, args), names, args)
    torch.save(window.state_dict(), out/'window.pt')
    windows = {v: v4.predict_window(window, v, store, args) for v in val}
    with SummaryWriter(out) as writer:
        # 两组都调用 V7 的 B 检测头，不启用中心采样。
        v7.train('B', store, ids, windows, args, alpha, out, writer)
    print('完成', out, flush=True)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    split = json.loads((v7.PREVIOUS/'split.json').read_text())
    config = json.loads((v6.BASE/'results.json').read_text())
    root = v6.MT.parent / f'v9-{datetime.now():%Y%m%d-%H%M%S}'
    root.mkdir()
    (root/'split.json').write_text(json.dumps(split))
    print(root, '训练', len(split['train']), '验证', len(split['val']), flush=True)
    folders = [v6.MT.with_name(f'{v6.MT.name}_{mode}') for mode in MODES]
    _prepare(split['train'] + split['val'], folders)
    for mode, folder in zip(MODES, folders):
        _train(folder, root/mode, split, Namespace(**config['config']), config['selected']['alpha'])


if __name__ == '__main__':
    main()
