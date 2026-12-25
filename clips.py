"""UCF101 视频级划分。先分组，再在线生成方向和速度标签。"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DATA = Path('data')
PILOT = 'BasketballDunk Diving HighJump LongJump PoleVault GolfSwing TennisSwing JumpRope PushUps BodyWeightSquats'.split()
SPEEDS = (0.5, 1.0, 2.0)
SPEED_IDS = tuple(range(len(SPEEDS)))
CROP_SCALES = (1.0, 0.875, 0.75, 0.66)
# 固定评估顺序：正放三档、倒放三档。
STATES = [(direction, speed) for direction in range(2) for speed in range(3)]
# 每种策略均匀覆盖六种状态；同一对共用时间中心、裁剪和翻转。
PAIRS = {
    'random': [(a, b) for a in STATES for b in STATES if a != b],
    'direction': [((d, s), (1 - d, s)) for d, s in STATES],
    'speed': [((d, s), (d, t)) for d, s in STATES for t in range(3) if t != s],
}


def training_states(paired):
    if not paired:
        return [random.choice(STATES)]
    pairs = PAIRS[paired]
    # 固定只抽一次，避免配对策略改变后续窗口和增强的随机序列。
    return pairs[int(random.random() * len(pairs))]


def ucf_split(classes, split):
    lists = DATA / 'ucfTrainTestlist'
    names = [row.split()[1] for row in (lists / 'classInd.txt').read_text().splitlines()]
    if classes == 10:
        names = sorted(PILOT)
    labels = {name: i for i, name in enumerate(names)}

    def entries(part):
        rows = (lists / f'{part}list{split:02}.txt').read_text().splitlines()
        for row in rows:
            path = DATA / 'UCF-101' / row.split()[0]
            if path.parent.name in labels:
                yield path, labels[path.parent.name]

    def group(path):
        return path.stem.rsplit('_c', 1)[0]

    groups = [set() for _ in names]
    pool = list(entries('train'))
    for path, label in pool:
        groups[label].add(group(path))
    rng = random.Random(42)
    held_out = {g for category in groups for g in rng.sample(sorted(category), 3)}
    train, val = [], []
    for path, label in pool:
        target = val if group(path) in held_out else train
        target.append((path, label))
    return names, train, val, list(entries('test'))


HMDB_MAPPING = {'golf': 'GolfSwing', 'pushup': 'PushUps', 'pullup': 'PullUps',
                'ride_bike': 'Biking', 'ride_horse': 'HorseRiding', 'fencing': 'Fencing'}


def hmdb_train(names):
    """HMDB51 split1 训练视频；动作专家只使用可映射类别，时间任务可使用全部视频。"""
    labels = {src: names.index(dst) for src, dst in HMDB_MAPPING.items() if dst in names}
    root = DATA / 'HMDB51' / 'train_split1'
    split_dir = DATA / 'HMDB51' / 'testTrainMulti_7030_splits'
    entries = []
    for split_file in sorted(split_dir.glob('*_test_split1.txt')):
        category = split_file.name.rsplit('_test_split', 1)[0]
        for line in split_file.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1] == '1':
                path = root / category / parts[0]
                if path.is_file():
                    entries.append((path, labels.get(category, -1)))
    if not entries:
        raise FileNotFoundError('缺少 data/HMDB51/train_split1 下的训练视频')
    return entries


def hmdb_test(names):
    # 只有语义接近的类别计入动作指标，其余仍参加两个时间任务。
    labels = {src: names.index(dst) for src, dst in HMDB_MAPPING.items() if dst in names}
    files = sorted((DATA / 'HMDB51' / 'test_split1').glob('*/*.avi'))
    if not files:
        raise FileNotFoundError('缺少 data/HMDB51/test_split1 下的 AVI')
    return [(path, labels.get(path.parent.name, -1)) for path in files]


def feasible_speeds(count, fps, frames=16, matched=True):
    """返回该视频能完整采样 16 帧的播放倍速索引。0.5× 几乎覆盖全部 HMDB 视频。"""
    if fps < 24:
        return []
    span = max(16, frames) if matched else frames
    offsets = (np.arange(span) - (span - 1) / 2) * fps / 12
    radius = abs(offsets[-1])
    return [i for i, speed in enumerate(SPEEDS) if count - 1 >= 2 * radius * speed]


def frame_indices(count, fps, frames, training, *, matched=False, speed_jitter=False, windows=1,
                  speeds=SPEED_IDS):
    """返回 [候选窗口, 速度, 帧]。匹配消融先检查全部候选，只解码所需的窗口。"""
    speed_ids = tuple(speeds)
    speed_values = tuple(SPEEDS[i] for i in speed_ids)
    span = max(16, frames) if matched else frames
    offsets = (np.arange(span) - (span - 1) / 2) * fps / 12
    radius = offsets[-1] * max(speed_values)
    if fps < 24 or count - 1 < 2 * radius:
        return None
    if training:
        center = random.uniform(radius, count - 1 - radius)
        times = center + np.outer(speed_values, offsets)
        candidates = [times]
        if matched or speed_jitter:
            # 三档互不重叠，最慢不低于 0.5×，最快不超过 2×。同源正反序只抽一次。
            base_rates = [(0.5, 0.55), (0.9, 1.1), (1.8, 2.0)]
            rates = tuple(random.uniform(*base_rates[i]) for i in speed_ids)
            jittered = center + np.outer(rates, offsets)
            # 对照组也消耗相同随机数并检查相同 PTS，避免改变后续裁剪或丢弃的视频。
            candidates = [jittered, times] if speed_jitter else [times, jittered]
    else:
        # 中心放首位，单窗口与三窗口共享完全相同的中心预测输入。
        middle = (count - 1) / 2
        centers = [middle]
        if matched or windows == 3:
            shift = 0.6 * (middle - radius)
            centers.extend([middle - shift, middle + shift])
        candidates = np.asarray(centers)[:, None, None] + np.outer(speed_values, offsets)
    # 24 FPS 的半整数帧位置固定向上取整，避免银行家舍入造成重复帧。
    return np.floor(np.asarray(candidates) + 0.5).astype(int)


def read_clip(path, frames, size, training, states, *, matched, speed_jitter, windows, multiscale_crop,
              speeds=SPEED_IDS, domain_augment=False):
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not video.isOpened():
            raise OSError(f'视频打开失败：{path}')
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = frame_indices(count, video.get(cv2.CAP_PROP_FPS), frames, training,
                                matched=matched, speed_jitter=speed_jitter, windows=windows, speeds=speeds)
        if indices is None:
            return None
        speed_pos = {speed: pos for pos, speed in enumerate(speeds)}
        start = (indices.shape[-1] - frames) // 2
        active = indices[:windows, :, start:start + frames]
        selected = np.stack([active[:, speed_pos[s], ::-1] if d else active[:, speed_pos[s]]
                             for d, s in states], axis=1)
        # AVI 标称帧数可能包含空帧。按实际 PTS 匹配，三档共用同一有效性判定。
        ticks = np.unique(indices)
        needed = set(selected.flat)
        video.set(cv2.CAP_PROP_POS_FRAMES, int(ticks[0]))
        if not video.grab():
            return None
        if video.get(cv2.CAP_PROP_PTS) > ticks[0]:
            # 有缺帧时，按帧号定位可能越过目标时间。
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if not video.grab():
                return None
        # 同一段视频的所有帧共享裁剪和水平翻转参数。
        x, y = (random.random(), random.random()) if training else (0.5, 0.5)
        flip = training and random.random() < 0.5
        # DataLoader 独立播种 NumPy；抽尺度不改变 Python 随机流中的时间中心和播放状态。
        if training and domain_augment:
            scale = random.uniform(0.68, 1.0)
            degrade_size = random.choice((112, 144, 176, 224))
            blur_sigma = random.choice((0.0, 0.0, 0.5, 1.0, 1.5))
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            gamma = random.uniform(0.85, 1.15)
        else:
            scale = np.random.choice(CROP_SCALES) if training and multiscale_crop else 1.0
            degrade_size = blur_sigma = None
            brightness = contrast = gamma = 1.0
        images = {}
        timestamps = {}
        for idx in ticks:
            while video.get(cv2.CAP_PROP_PTS) < idx:
                if not video.grab():
                    return None
            timestamps[idx] = video.get(cv2.CAP_PROP_PTS)
            if idx not in needed:
                continue
            ok, image = video.retrieve()
            if not ok:
                raise OSError(f'视频读取失败：{path} 第 {idx} 帧')
            h, w = image.shape[:2]
            side = round(min(h, w) * scale)
            left, top = round((w - side) * x), round((h - side) * y)
            crop = image[top:top + side, left:left + side]
            if training and domain_augment:
                work_size = min(size, degrade_size)
                crop = cv2.resize(crop, (work_size, work_size))
                if blur_sigma:
                    crop = cv2.GaussianBlur(crop, (0, 0), blur_sigma)
                crop = crop.astype(np.float32) * brightness
                mean = crop.mean(axis=(0, 1), keepdims=True)
                crop = (crop - mean) * contrast + mean
                crop = np.clip(crop / 255.0, 0, 1) ** gamma * 255.0
                crop = np.clip(crop, 0, 255).astype(np.uint8)
                rgb = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB)
            else:
                rgb = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB)
            images[idx] = rgb[:, ::-1] if flip else rgb
        if any(len({timestamps[i] for i in row}) < len(row) for window in indices for row in window):
            return None  # 不允许把缺帧导致的重复画面当作慢放线索
        return torch.from_numpy(np.stack([images[i] for i in selected.flat])).permute(0, 3, 1, 2)
    finally:
        video.release()


def _decode_indices(video, path, indices, frames, size, *, flip=False, per_frame_crop=False,
                    shared_scale=1.0, shared_x=0.5, shared_y=0.5):
    """按给定帧号解码，保持与 read_clip 相同的 PTS 和裁剪规则。"""
    indices = np.asarray(indices, dtype=int)
    ticks = np.unique(indices)
    needed = set(indices.tolist())
    video.set(cv2.CAP_PROP_POS_FRAMES, int(ticks[0]))
    if not video.grab():
        return None
    if video.get(cv2.CAP_PROP_PTS) > ticks[0]:
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not video.grab():
            return None
    # 逐帧裁剪只做小幅位置抖动，避免把随机位移误当成运动速度。
    frame_scale = random.choice((1.0, 0.9, 0.8)) if per_frame_crop else shared_scale
    images = {}
    timestamps = {}
    for idx in ticks:
        while video.get(cv2.CAP_PROP_PTS) < idx:
            if not video.grab():
                return None
        timestamps[idx] = video.get(cv2.CAP_PROP_PTS)
        if idx not in needed:
            continue
        ok, image = video.retrieve()
        if not ok:
            raise OSError(f'视频读取失败：{path} 第 {idx} 帧')
        h, w = image.shape[:2]
        if per_frame_crop:
            # 每帧独立小幅抖动，同时用亮度扰动打破静态外观线索。
            scale = frame_scale
            x = 0.5 + random.uniform(-0.02, 0.02)
            y = 0.5 + random.uniform(-0.02, 0.02)
        else:
            scale, x, y = shared_scale, shared_x, shared_y
        side = round(min(h, w) * scale)
        left, top = round((w - side) * x), round((h - side) * y)
        crop = image[top:top + side, left:left + side]
        rgb = cv2.cvtColor(cv2.resize(crop, (size, size)), cv2.COLOR_BGR2RGB)
        if per_frame_crop:
            gain = random.uniform(0.9, 1.1)
            rgb = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        images[idx] = rgb[:, ::-1] if flip else rgb
    if len({timestamps[i] for i in indices}) < len(indices):
        return None
    return torch.from_numpy(np.stack([images[i] for i in indices])).permute(0, 3, 1, 2)


def read_eval_clip(path, frames, size, direction, rate):
    """按指定倍率从视频中心解码一个评估片段，用于迭代速度修正。"""
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not video.isOpened():
            raise OSError(f'视频打开失败：{path}')
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        offsets = (np.arange(frames) - (frames - 1) / 2) * fps / 12
        radius = abs(offsets[-1]) * rate
        if fps < 24 or count - 1 < 2 * radius:
            return None
        center = (count - 1) / 2
        indices = np.floor(center + rate * offsets + 0.5).astype(int)
        if indices[0] < 0 or indices[-1] >= count or np.any(np.diff(indices) <= 0):
            return None
        if direction:
            indices = indices[::-1]
        return _decode_indices(video, path, indices, frames, size, flip=False)
    finally:
        video.release()


def read_time_varying_clip(path, frames, size, direction, speed_ids, *, per_frame_crop=False):
    """生成帧间速度变化的片段，返回 RGB 序列和每个时间步的速度类别。"""
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not video.isOpened():
            raise OSError(f'视频打开失败：{path}')
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        if fps < 24 or count < frames + 4:
            return None
        base = fps / 12.0
        classes = [random.choice(tuple(speed_ids)) for _ in range(frames - 1)]
        # 与常速采样一致：0.5× 间隔更密，2× 间隔更稀。
        gaps = [base * SPEEDS[c] for c in classes]
        positions = np.concatenate([[0.0], np.cumsum(gaps)])
        total = positions[-1]
        if total > count - 1:
            return None
        start = random.uniform(0, count - 1 - total)
        indices = np.floor(start + positions + 0.5).astype(int)
        if np.any(np.diff(indices) <= 0):
            return None
        if direction:
            indices = indices[::-1]
            classes = classes[::-1]
        images = _decode_indices(video, path, indices, frames, size,
                                 flip=False, per_frame_crop=per_frame_crop)
        if images is None:
            return None
        labels = torch.tensor(classes + [-1], dtype=torch.long)
        return images, labels
    finally:
        video.release()


def optical_flow(images, flow_size=224):
    """把 RGB 片段转成连续帧的光流幅值；只用幅值，避免把播放方向当成速度线索。"""
    # images: [样本数, 帧数, 3, H, W]，uint8 RGB。
    samples, frames = images.shape[:2]
    output = np.zeros((samples, frames, 1, flow_size, flow_size), dtype=np.float32)
    if hasattr(cv2, 'DISOpticalFlow_create'):
        flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        compute = lambda a, b: flow_engine.calc(a, b, None)
    else:
        compute = lambda a, b: cv2.calcOpticalFlowFarneback(
            a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    for sample in range(samples):
        grayscale = []
        for frame in images[sample]:
            rgb = frame.permute(1, 2, 0).contiguous().numpy()
            gray = cv2.cvtColor(cv2.resize(rgb, (flow_size, flow_size)), cv2.COLOR_RGB2GRAY)
            grayscale.append(gray)
        for t in range(1, frames):
            flow = compute(grayscale[t - 1], grayscale[t])
            magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            output[sample, t, 0] = magnitude / 5.0
    return torch.from_numpy(output)


class Clips(Dataset):
    def __init__(self, entries, frames, size, training=False, paired=False, *,
                 matched=False, speed_jitter=False, windows=1, multiscale_crop=False, speeds=SPEED_IDS,
                 domain_augment=False, return_flow=False, flow_size=224, multi_window=1):
        self.entries = entries
        self.frames = frames
        self.size = size
        self.training = training
        self.paired = paired
        self.matched = matched
        self.speed_jitter = training and speed_jitter
        self.windows = 1 if training else windows
        self.multiscale_crop = multiscale_crop
        self.speeds = tuple(speeds)
        self.domain_augment = training and domain_augment
        self.return_flow = return_flow
        self.flow_size = flow_size
        self.multi_window = training and int(multi_window) > 1
        self.multi_window_count = int(multi_window) if self.multi_window else 1

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, action = self.entries[index]
        if self.multi_window:
            # 每个源视频独立抽取多个时间中心，而不是重复同一个窗口。
            image_windows, target_windows = [], []
            for _ in range(self.multi_window_count):
                states = training_states(self.paired)
                images = read_clip(path, self.frames, self.size, True, states,
                                   matched=self.matched, speed_jitter=self.speed_jitter, windows=1,
                                   multiscale_crop=self.multiscale_crop, speeds=self.speeds,
                                   domain_augment=self.domain_augment)
                if images is None:
                    continue
                image_windows.append(images.view(len(states), self.frames, *images.shape[1:]))
                target_windows.append(torch.tensor([[action, d, s] for d, s in states]))
            if not image_windows:
                return None
            images = torch.cat(image_windows, 0)
            targets = torch.cat(target_windows, 0)
            if self.return_flow:
                return images, targets, optical_flow(images, self.flow_size)
            return images, targets
        if self.training:
            states = training_states(self.paired)
        else:
            states = [state for state in STATES if state[1] in self.speeds]
        images = read_clip(path, self.frames, self.size, self.training, states,
                           matched=self.matched, speed_jitter=self.speed_jitter, windows=self.windows,
                           multiscale_crop=self.multiscale_crop, speeds=self.speeds,
                           domain_augment=self.domain_augment)
        if images is None:
            return None
        images = images.unflatten(0, (self.windows * len(states), self.frames))
        targets = torch.tensor([[action, d, s] for d, s in states])
        if self.return_flow:
            return images, targets, optical_flow(images, self.flow_size)
        return images, targets


def collate(samples):
    valid = [s for s in samples if s is not None]
    if not valid:
        return None
    if len(valid[0]) == 3:
        images, targets, flows = zip(*valid)
        return torch.cat(images), torch.cat(targets), torch.cat(flows)
    images, targets = zip(*valid)
    return torch.cat(images), torch.cat(targets)
