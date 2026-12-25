"""可被智能体调用的视频分析工具。

核心交付：动作识别、正倒放识别、粗时间定位（动作性区间 + 动作分类）。
倍速模型不放入默认工具白名单，避免把定义不严谨的绝对倍速当作稳定能力。
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from clips import read_clip
from experts import Expert, task_classes
from localize import FeatureExtractor, TemporalLocalizer, decode_segments
from localize_real import read_features

ACTION_CKPT = Path('runs/experts/action-hmdb-20261225-110522/best.pt')
DIRECTION_CKPT = Path('runs/experts/stage3-20261220-130045/direction-full/best.pt')
LOCALIZER_CKPT = Path('runs/localization/multithumos-real-20261221-223832/best.pt')
LOCALIZATION_ACTION_CKPT = Path('runs/experts/full-20261219-154014/action/best.pt')
UCF_LIST = Path('data/ucfTrainTestlist/classInd.txt')
MULTITHUMOS_CLASSES = Path('data/MultiTHUMOS/multithumos/class_list.txt')
MULTITHUMOS_ANNOTATIONS = Path('data/MultiTHUMOS/multithumos/annotations')
UCF_VIDEOS = Path('data/UCF-101')
HMDB_VIDEOS = Path('data/HMDB51/test_split1')
MULTITHUMOS_VIDEOS = Path('data/MultiTHUMOS/videos')
THUMOS_ANNOTATIONS = Path('data/THUMOS14/annotations')
LOCALIZATION_FEATURE_CACHE = Path('runs/localization/features_multithumos')

ALLOWED_VIDEO_ROOTS = [Path('.').resolve(), Path('/datasets').resolve(), Path('/tmp').resolve()]


def register_video_root(value: str | Path) -> Path:
    """允许用户在本地文件管理器中显式选择的视频目录。"""
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ToolError(f'目录不存在：{path}')
    if path not in ALLOWED_VIDEO_ROOTS:
        ALLOWED_VIDEO_ROOTS.append(path)
    return path

_CATALOG = None
_DURATION_CACHE = {}
_ACTION_ALIASES = {
    'dive': 'Diving', 'diving': 'Diving',
    'golf': 'GolfSwing', 'golfswing': 'GolfSwing',
    'pushup': 'PushUps', 'pushups': 'PushUps',
    'pullup': 'PullUps', 'pullups': 'PullUps',
    'basketball': 'BasketballDunk',
    'tennis': 'TennisSwing',
    'volleyball': 'VolleyballSpiking',
    'soccer': 'SoccerPenalty',
    'baseball': 'BaseballPitch',
    'cricket': 'CricketShot',
    'highjump': 'HighJump', 'longjump': 'LongJump',
    'polevault': 'PoleVault', 'shotput': 'Shotput',
    'javelin': 'JavelinThrow', 'hammer': 'HammerThrow',
    'discus': 'ThrowDiscus', 'billiards': 'Billiards',
    'cleanandjerk': 'CleanAndJerk',
}
_ACTION_ZH = {
    '跳水': 'Diving', '悬崖跳水': 'CliffDiving', '高尔夫': 'GolfSwing',
    '网球': 'TennisSwing', '排球': 'VolleyballSpiking', '篮球': 'BasketballDunk',
    '足球': 'SoccerPenalty', '保龄球': 'CricketBowling', '台球': 'Billiards',
    '跳高': 'HighJump', '跳远': 'LongJump', '撑杆跳': 'PoleVault',
    '铅球': 'Shotput', '标枪': 'JavelinThrow', '链球': 'HammerThrow',
    '铁饼': 'ThrowDiscus', '举重': 'CleanAndJerk', '棒球': 'BaseballPitch',
}


def _norm_action(value: str) -> str:
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', str(value).lower())


def _canonical_action(value: str, names=None) -> str | None:
    """把用户写法映射到数据集里的规范类别名。"""
    text = str(value).strip()
    if text in _ACTION_ZH:
        text = _ACTION_ZH[text]
    key = _norm_action(text)
    if key in _ACTION_ALIASES:
        return _ACTION_ALIASES[key]
    if names:
        for name in sorted(names, key=len, reverse=True):
            if _norm_action(name) == key:
                return name
    return text


def _probe_duration(path: Path):
    key = str(path)
    if key in _DURATION_CACHE:
        return _DURATION_CACHE[key]
    value = None
    if path.is_file():
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            if fps > 0 and frames > 0:
                value = round(frames / fps, 2)
        finally:
            cap.release()
    _DURATION_CACHE[key] = value
    return value


def _ucf_names():
    return [row.split()[1] for row in UCF_LIST.read_text().splitlines() if row.strip()]


def _multi_names():
    names = []
    for line in MULTITHUMOS_CLASSES.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            names.append(parts[1])
    return names


def _read_annotations(root: Path, suffix: str):
    """读取 THUMOS/MultiTHUMOS 风格的 class/video/start/end 标注。"""
    records = defaultdict(list)
    for file in sorted(root.glob('*.txt')):
        action = file.stem.removesuffix(suffix)
        for line in file.read_text(errors='ignore').splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                start, end = float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if end > start:
                records[parts[0]].append((action, start, end))
    return records


def _build_catalog():
    """建立本地视频目录和标注索引，只构造一次。"""
    records = []
    ucf_names = _ucf_names()
    ucf_ids = {name: i + 1 for i, name in enumerate(ucf_names)}
    membership = defaultdict(set)
    for split in (1, 2, 3):
        for part in ('train', 'test'):
            path = UCF_LIST.parent / f'{part}list0{split}.txt'
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.strip():
                        membership[line.split()[0]].add(f'{part}{split}')
    for name in ucf_names:
        folder = UCF_VIDEOS / name
        if not folder.is_dir():
            continue
        for video in sorted(folder.glob('*.avi')):
            records.append({
                'dataset': 'ucf101', 'video_id': video.stem, 'path': str(video),
                'action': name, 'class_id': ucf_ids[name],
                'split': sorted(membership.get(f'{name}/{video.name}', set())),
                'available': True, 'duration': None, 'intervals': [],
            })
    hmdb_names = sorted(p.name for p in HMDB_VIDEOS.iterdir() if p.is_dir())
    for index, name in enumerate(hmdb_names, 1):
        for video in sorted((HMDB_VIDEOS / name).glob('*.avi')):
            records.append({
                'dataset': 'hmdb51', 'video_id': video.stem, 'path': str(video),
                'action': name, 'class_id': index, 'split': ['test'],
                'available': True, 'duration': None, 'intervals': [],
            })
    multi_names = _multi_names()
    multi_ann = _read_annotations(MULTITHUMOS_ANNOTATIONS, '')
    available_multi = {p.stem for p in MULTITHUMOS_VIDEOS.glob('*.mp4')}
    for vid in sorted(multi_ann):
        intervals = [{'action': a, 'start': round(s, 2), 'end': round(e, 2)}
                     for a, s, e in multi_ann[vid]]
        path = MULTITHUMOS_VIDEOS / f'{vid}.mp4'
        duration = _probe_duration(path) if vid in available_multi else round(max(e for _, _, e in multi_ann[vid]), 2)
        records.append({
            'dataset': 'multithumos', 'video_id': vid, 'path': str(path),
            'action': None, 'class_id': None,
            'split': ['test'] if vid.startswith('video_test') else ['validation'],
            'available': vid in available_multi, 'duration': duration,
            'actions': sorted({a for a, _, _ in multi_ann[vid]}), 'intervals': intervals,
        })
    thumos_ann = {}
    val_root = THUMOS_ANNOTATIONS / 'annotation'
    test_root = THUMOS_ANNOTATIONS / 'TH14_Temporal_Annotations_Test' / 'annotations' / 'annotation'
    if val_root.is_dir():
        thumos_ann.update(_read_annotations(val_root, '_val'))
    if test_root.is_dir():
        for vid, items in _read_annotations(test_root, '_test').items():
            thumos_ann.setdefault(vid, []).extend(items)
    thumos_classes = sorted({a for items in thumos_ann.values() for a, _, _ in items})
    for vid in sorted(thumos_ann):
        intervals = [{'action': a, 'start': round(s, 2), 'end': round(e, 2)}
                     for a, s, e in thumos_ann[vid]]
        records.append({
            'dataset': 'thumos14', 'video_id': vid, 'path': str(THUMOS_ANNOTATIONS / f'{vid}.mp4'),
            'action': None, 'class_id': None,
            'split': ['test'] if vid.startswith('video_test') else ['validation'],
            'available': False, 'duration': round(max(e for _, _, e in thumos_ann[vid]), 2),
            'actions': sorted({a for a, _, _ in thumos_ann[vid]}), 'intervals': intervals,
        })
    classes = {
        'ucf101': ucf_names,
        'hmdb51': hmdb_names,
        'multithumos': multi_names,
        'thumos14': thumos_classes,
    }
    summaries = {}
    for dataset in ('ucf101', 'hmdb51', 'multithumos', 'thumos14'):
        items = [r for r in records if r['dataset'] == dataset]
        summaries[dataset] = {
            'classes': len(classes[dataset]),
            'videos': len(items),
            'available_videos': sum(bool(r['available']) for r in items),
            'annotations': sum(len(r['intervals']) for r in items),
        }
    return {'records': records, 'classes': classes, 'summaries': summaries}


def catalog():
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = _build_catalog()
    return _CATALOG


def extract_action_names(text: str):
    """从自然语言中提取规范动作名，供规则规划和目录检索复用。"""
    data = catalog()
    names = sorted({n for values in data['classes'].values() for n in values})
    return _extract_actions_from_text(text, names)


def _extract_actions_from_text(text, names):
    lowered = text.lower()
    found = []
    # 中文别名和英文类别名都支持；长名称优先，避免 Diving 抢占 CliffDiving。
    candidates = [(name, name) for name in names] + [(zh, en) for zh, en in _ACTION_ZH.items()]
    for key, canonical in sorted(candidates, key=lambda x: len(x[0]), reverse=True):
        if key.lower() in lowered and canonical not in found:
            found.append(canonical)
            lowered = lowered.replace(key.lower(), ' ')
    return found


def _dataset_from_text(text):
    lowered = text.lower()
    if 'multithumos' in lowered or 'multi thumos' in lowered:
        return 'multithumos'
    if 'thumos14' in lowered or 'thumos' in lowered:
        return 'thumos14'
    if 'hmdb' in lowered:
        return 'hmdb51'
    if 'ucf' in lowered:
        return 'ucf101'
    return None


def video_catalog_query(dataset=None, action=None, actions=None, split=None,
                        min_duration=None, max_duration=None, multi_action=None,
                        limit=10, summary_only=False, query=None,
                        sample='first', seed=None, available_only=False):
    """查询本地视频目录和标注，返回精确数量、路径、集合统计和时间区间。"""
    if limit is None:
        limit = 10
    limit = int(limit)
    if not 1 <= limit <= 50:
        raise ToolError('limit 需在 1 到 50 之间')
    if sample not in ('first', 'random'):
        raise ToolError('sample 仅支持 first / random')
    if seed is not None and not isinstance(seed, int):
        raise ToolError('seed 需为整数')
    if min_duration is not None and min_duration < 0:
        raise ToolError('min_duration 不能为负')
    if max_duration is not None and max_duration < 0:
        raise ToolError('max_duration 不能为负')
    data = catalog()
    names = sorted({n for values in data['classes'].values() for n in values})
    if query and not any((dataset, action, actions)):
        dataset = _dataset_from_text(query)
        extracted = _extract_actions_from_text(query, names)
        if extracted:
            action = extracted[0] if len(extracted) == 1 else None
            actions = extracted if len(extracted) > 1 else None
        lowered = query.lower()
        if not split:
            for key in ('train', 'test', 'val', 'validation'):
                if key in lowered:
                    split = key
                    break
        if '随机' in query or 'random' in lowered:
            sample = 'random'
        if ('路径' in query or 'path' in lowered) and limit == 10:
            limit = 1
        match = re.search(r'(\d+)\s*(?:个|段|条|视频)', query)
        if match:
            limit = max(1, min(50, int(match.group(1))))
    dataset = (dataset or '').strip().lower() or None
    if dataset:
        dataset = {'ucf': 'ucf101', 'hmdb': 'hmdb51', 'multi': 'multithumos'}.get(dataset, dataset)
        if dataset not in data['summaries']:
            raise ToolError('dataset 仅支持 ucf101 / hmdb51 / multithumos / thumos14')
    requested = []
    if actions:
        requested = [str(a).strip() for a in actions if str(a).strip()]
    elif action:
        requested = [str(action).strip()]
    requested = [_canonical_action(a, names) for a in requested]
    requested = [a for a in requested if a]
    split = (split or '').strip().lower() or None
    if split in ('validation', 'val'):
        split = 'validation'
    if split == 'train':
        split = 'train'
    if split == 'test':
        split = 'test'

    def action_matches(record, target):
        if record['dataset'] == 'multithumos':
            return any(_norm_action(a) == _norm_action(target) for a in record['actions'])
        return _norm_action(record.get('action', '')) == _norm_action(target)

    matched = []
    matched_count = 0
    matched_intervals = 0
    matched_actions = Counter()
    matched_datasets = Counter()
    matched_splits = Counter()
    matched_durations = []
    available_count = 0
    annotated_count = 0
    multi_action_count = 0
    for record in data['records']:
        if dataset and record['dataset'] != dataset:
            continue
        if available_only and not record.get('available', False):
            continue
        if requested and not all(action_matches(record, a) for a in requested):
            continue
        if multi_action is True:
            if record['dataset'] not in ('multithumos', 'thumos14'):
                continue
            if len(record.get('actions', [])) < 2:
                continue
        if split:
            memberships = record.get('split', [])
            if split in ('train', 'test'):
                if not any(m == split or m.startswith(split) for m in memberships):
                    continue
            elif split == 'validation':
                if not any(m in ('validation', 'val') for m in memberships):
                    continue
            elif split not in memberships:
                continue
        if min_duration is not None or max_duration is not None:
            duration = record.get('duration')
            if duration is None:
                duration = _probe_duration(Path(record['path']))
                record['duration'] = duration
            if duration is None:
                continue
            if min_duration is not None and duration < min_duration:
                continue
            if max_duration is not None and duration > max_duration:
                continue
        if requested and record['dataset'] in ('multithumos', 'thumos14'):
            record_intervals = [i for i in record['intervals']
                                if any(_norm_action(i['action']) == _norm_action(a) for a in requested)]
        else:
            record_intervals = record['intervals']
        matched_intervals += len(record_intervals)
        matched_count += 1
        available_count += int(bool(record.get('available')))
        annotated_count += int(bool(record.get('intervals')))
        multi_action_count += int(len(record.get('actions', [])) >= 2)
        matched_datasets[record['dataset']] += 1
        families = set()
        for membership in record.get('split', []):
            if membership.startswith('train'):
                families.add('train')
            elif membership.startswith('test'):
                families.add('test')
            elif membership in ('validation', 'val'):
                families.add('validation')
            else:
                families.add(membership)
        for family in families:
            matched_splits[family] += 1
        for label in (record.get('actions') or ([record.get('action')] if record.get('action') else [])):
            matched_actions[label] += 1
        if record.get('duration') is not None:
            matched_durations.append(float(record['duration']))
        if summary_only:
            continue
        item = {k: record[k] for k in ('dataset', 'video_id', 'path', 'action', 'class_id',
                                       'split', 'available', 'duration') if k in record}
        if record['dataset'] in ('multithumos', 'thumos14'):
            item['actions'] = record['actions']
            item['intervals'] = record_intervals
            item['action_count'] = len(record['actions'])
        matched.append(item)

    # 优先返回本地真实可用的视频，避免示例全部落在未下载视频上。
    matched.sort(key=lambda item: (not item.get('available', False),
                                   item.get('dataset', ''), item.get('video_id', '')))
    if sample == 'random' and matched:
        pool = [item for item in matched if item.get('available', False)] or matched
        rng = random.Random(seed) if seed is not None else random
        selected = rng.sample(pool, min(limit, len(pool)))
    else:
        selected = matched[:limit]
    # 统计查询类别信息，特别是 UCF 的类别编号和该类视频数量。
    class_matches = []
    if requested:
        for target in requested:
            for ds in (['ucf101'] if not dataset else [dataset]):
                for name in data['classes'].get(ds, []):
                    if _norm_action(name) == _norm_action(target):
                        if ds == 'ucf101':
                            count = sum(1 for r in data['records']
                                        if r['dataset'] == ds and r.get('action') == name)
                            class_matches.append({'dataset': ds, 'name': name,
                                                  'id': name and data['classes']['ucf101'].index(name) + 1,
                                                  'video_count': count})
                        else:
                            class_matches.append({'dataset': ds, 'name': name})
    collection = {
        'matched_videos': matched_count,
        'available_videos': available_count,
        'unavailable_videos': matched_count - available_count,
        'annotated_videos': annotated_count,
        'multi_action_videos': multi_action_count,
        'matched_annotations': matched_intervals,
        'datasets': dict(matched_datasets),
        'splits': dict(matched_splits),
        'actions': dict(matched_actions.most_common(10)),
        'duration_known_videos': len(matched_durations),
        'total_duration_seconds': round(sum(matched_durations), 2) if matched_durations else 0.0,
        'mean_duration_seconds': round(sum(matched_durations) / len(matched_durations), 2)
        if matched_durations else None,
        'min_duration_seconds': round(min(matched_durations), 2) if matched_durations else None,
        'max_duration_seconds': round(max(matched_durations), 2) if matched_durations else None,
    }
    result = {
        'tool': 'video_catalog_query',
        'query': {'dataset': dataset, 'actions': requested, 'split': split,
                  'min_duration': min_duration, 'max_duration': max_duration,
                  'multi_action': multi_action, 'limit': limit,
                  'sample': sample, 'seed': seed, 'available_only': available_only},
        'summary': {
            'datasets': data['summaries'],
            'matched_videos': matched_count,
            'available_videos': available_count,
            'unavailable_videos': matched_count - available_count,
            'annotated_videos': annotated_count,
            'multi_action_videos': multi_action_count,
            'matched_annotations': matched_intervals,
            'returned': len(selected),
        },
        'collection': collection,
        'classes': class_matches,
        'results': selected,
        'note': '目录和标注来自本地真实文件；duration 为视频时长，intervals 为标注区间。',
    }
    return result


class ToolError(ValueError):
    """用户可读的工具参数或运行错误。"""


def _safe_video_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    if not any(path == root or root in path.parents for root in ALLOWED_VIDEO_ROOTS):
        raise ToolError('视频路径不在允许目录内')
    if path.suffix.lower() not in {'.avi', '.mp4', '.mov', '.mkv', '.webm'}:
        raise ToolError('仅支持 avi/mp4/mov/mkv/webm 视频')
    if not path.is_file():
        raise ToolError(f'视频不存在：{value}')
    if path.stat().st_size == 0:
        raise ToolError('视频文件为空')
    return path


def _load_expert(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = argparse.Namespace(**ckpt['config'])
    model = Expert(
        ckpt['task'], task_classes(cfg), cfg.frames, weights=None,
        speed_head=getattr(cfg, 'speed_head', 'standard'),
        motion_multiscale=getattr(cfg, 'motion_multiscale', False),
        head_mlp=getattr(cfg, 'head_mlp', False),
        flow=getattr(cfg, 'flow', False),
        flow_size=getattr(cfg, 'flow_size', 224),
        time_varying=getattr(cfg, 'time_varying', False),
    )
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()
    return model, ckpt


def _read_windows(path: Path, frames=16, size=224, windows=3):
    """按训练时的 12fps 中心采样读取 1× 正放片段；返回 [windows, frames, C, H, W]。"""
    raw = read_clip(path, frames, size, False, [(0, 1)], matched=True,
                    speed_jitter=False, windows=windows, multiscale_crop=False, speeds=(1,))
    if raw is not None:
        return raw.view(windows, frames, 3, size, size)
    clip = read_segment_clip(path, 0.0, None, frames=frames, size=size)
    return clip.unsqueeze(0)


def read_segment_clip(path: Path, start: float, end: float | None, frames=16, size=224):
    """从视频的 [start, end] 秒区间均匀抽取 frames 帧，用于片段分类。"""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not cap.isOpened():
            raise ToolError(f'视频打开失败：{path.name}')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ToolError('视频没有可解码帧')
        duration = total / fps
        start = max(0.0, float(start))
        end = duration if end is None else min(duration, float(end))
        if end <= start:
            raise ToolError('片段起止时间无效')
        wanted = np.floor(np.linspace(start * fps, max(start * fps, end * fps - 1), frames)).astype(int)
        wanted = np.clip(wanted, 0, total - 1)
        wanted_set = set(wanted.tolist())
        images = {}
        pos = 0
        last_idx = int(wanted.max())
        while pos <= last_idx:
            ok, image = cap.read()
            if not ok:
                break
            if pos in wanted_set:
                h, w = image.shape[:2]
                side = min(h, w)
                left, top = (w - side) // 2, (h - side) // 2
                crop = image[top:top + side, left:left + side]
                rgb = cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB)
                images[pos] = rgb
            pos += 1
        if not images:
            raise ToolError('视频解码失败')
        # 缺帧时使用最近已解码帧，避免返回空张量。
        available = sorted(images)
        chosen = []
        for idx in wanted:
            if idx in images:
                chosen.append(images[idx])
            else:
                nearest = min(available, key=lambda k: abs(k - int(idx)))
                chosen.append(images[nearest])
        return torch.from_numpy(np.stack(chosen)).permute(0, 3, 1, 2).float()
    finally:
        cap.release()


class VideoToolbox:
    """懒加载三个模型；同一进程只加载一次。"""

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self._action = None
        self._action_names = None
        self._direction = None
        self._localizer = None
        self._extractor = None
        self._ucf_names = None
        self._feature_cache = {}
        self._localizer_cache = {}
        self._segment_action_cache = {}
        self._multi = None

    # ---------- 模型加载 ----------
    def action_model(self):
        if self._action is None:
            self._action, ckpt = _load_expert(ACTION_CKPT, self.device)
            self._action_names = ckpt['names']
        return self._action

    def action_names(self):
        if self._ucf_names is None:
            self._ucf_names = [row.split()[1] for row in UCF_LIST.read_text().splitlines() if row.strip()]
        return self._ucf_names

    def direction_model(self):
        if self._direction is None:
            self._direction, _ = _load_expert(DIRECTION_CKPT, self.device)
        return self._direction

    def localizer_model(self):
        if self._localizer is None:
            ckpt = torch.load(LOCALIZER_CKPT, map_location='cpu', weights_only=True)
            cfg = ckpt['config']
            self._localizer = TemporalLocalizer(cfg.get('dim', 2048)).to(self.device).eval()
            self._localizer.load_state_dict(ckpt['model'])
            self._localizer_cfg = cfg
        return self._localizer

    def feature_extractor(self):
        if self._extractor is None:
            self._extractor = FeatureExtractor(LOCALIZATION_ACTION_CKPT).to(self.device).eval()
        return self._extractor

    # ---------- 工具 1：动作识别 ----------
    def analyze_action(self, video: str, top_k: int = 3):
        path = _safe_video_path(video)
        top_k = int(top_k)
        if not 1 <= top_k <= 10:
            raise ToolError('top_k 需在 1 到 10 之间')
        clips = _read_windows(path, windows=3).to(self.device)
        model = self.action_model()
        with torch.inference_mode(), torch.autocast('cuda' if self.device.type == 'cuda' else 'cpu',
                                                    dtype=torch.bfloat16):
            logits = model(clips).float()
        probs = logits.softmax(-1).mean(0)
        values, indices = probs.topk(min(top_k, probs.numel()))
        names = self.action_names()
        predictions = [{'label': names[int(i)], 'confidence': round(float(v), 4)}
                       for v, i in zip(values, indices)]
        return {'tool': 'analyze_action', 'video': str(path), 'prediction': predictions[0],
                'top_k': predictions, 'windows': clips.shape[0]}

    # ---------- 工具 2：正倒放识别 ----------
    def analyze_direction(self, video: str):
        path = _safe_video_path(video)
        clips = _read_windows(path, windows=3).to(self.device)
        model = self.direction_model()
        with torch.inference_mode(), torch.autocast('cuda' if self.device.type == 'cuda' else 'cpu',
                                                    dtype=torch.bfloat16):
            logits = model(clips).float()
        probs = logits.softmax(-1).mean(0).cpu().tolist()
        forward, reverse = probs[0], probs[1]
        return {'tool': 'analyze_direction', 'video': str(path),
                'label': '正放' if forward >= reverse else '倒放',
                'forward_probability': round(forward, 4),
                'reverse_probability': round(reverse, 4),
                'windows': clips.shape[0]}

    # ---------- 工具 3：粗时间定位 ----------
    def _localizer_probability(self, features: torch.Tensor):
        model = self.localizer_model()
        cfg = self._localizer_cfg
        window, stride = int(cfg.get('window', 128)), int(cfg.get('eval_stride', 32))
        n = len(features)
        starts = list(range(0, max(1, n - window + 1), stride))
        if not starts or starts[-1] + window < n:
            starts.append(max(0, n - window))
        acc = torch.zeros(n, 3)
        count = torch.zeros(n, 1)
        for i in range(0, len(starts), 16):
            chunks, spans = [], []
            for s in starts[i:i + 16]:
                e = min(s + window, n)
                chunk = torch.zeros(window, features.size(1))
                chunk[:e - s] = features[s:e].float()
                chunks.append(chunk)
                spans.append((s, e))
            with torch.inference_mode(), torch.autocast('cuda' if self.device.type == 'cuda' else 'cpu',
                                                        dtype=torch.bfloat16):
                probs = model(torch.stack(chunks).to(self.device)).float().sigmoid().cpu()
            for p, (s, e) in zip(probs, spans):
                acc[s:e] += p[:e - s]
                count[s:e] += 1
        return (acc / count.clamp_min(1)).numpy()

    def find_action_events(self, video: str, action: str | None = None,
                           top_k: int = 5, threshold: float = 0.6,
                           min_seconds: float = 0.67, max_segments: int = 8,
                           min_confidence: float = 0.0, classify: bool = True):
        """长视频动作事件检索：粗定位候选区间，再按目标动作概率排序并返回证据帧。"""
        path = _safe_video_path(video)
        if action is not None:
            if not isinstance(action, str) or not action.strip():
                raise ToolError('action 不能为空')
            action = _canonical_action(action, self.action_names())
        threshold = float(threshold)
        if not 0.05 <= threshold <= 0.95:
            raise ToolError('threshold 需在 0.05 到 0.95 之间')
        if not 0.1 <= min_seconds <= 30:
            raise ToolError('min_seconds 需在 0.1 到 30 之间')
        if not 0 <= min_confidence <= 1:
            raise ToolError('min_confidence 需在 0 到 1 之间')
        max_segments = int(max_segments)
        if not 1 <= max_segments <= 30:
            raise ToolError('max_segments 需在 1 到 30 之间')
        top_k = int(top_k)
        if not 1 <= top_k <= 20:
            raise ToolError('top_k 需在 1 到 20 之间')
        key = str(path)
        if key not in self._feature_cache:
            cache_file = LOCALIZATION_FEATURE_CACHE / f'{path.stem}.pt'
            result = None
            if cache_file.exists():
                cached = torch.load(cache_file, map_location='cpu', weights_only=False)
                features = cached.get('features')
                times = cached.get('times')
                if features is not None and times is not None and len(features) == len(times):
                    result = (features, np.asarray(times, dtype=np.float32))
            if result is None:
                extractor = self.feature_extractor()
                result = read_features(path, extractor, fps=12, size=224)
            if result is None:
                raise ToolError('无法从视频提取逐帧特征')
            self._feature_cache[key] = result
        features, times = self._feature_cache[key]
        if key not in self._localizer_cache:
            self._localizer_cache[key] = self._localizer_probability(features)
        prob = self._localizer_cache[key]
        fps = 12.0
        min_len = max(2, int(round(min_seconds * fps)))
        segments = decode_segments(prob[:, 0], threshold=threshold, min_len=min_len)
        merged = []
        for s, e in segments:
            if merged and s - merged[-1][1] <= 2:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        segments = merged
        names = self.action_names()
        action_model = self.action_model() if (classify or action) else None
        target_index = None
        if action:
            if action not in names:
                raise ToolError(f'动作专家不支持该类别：{action}；支持 UCF101 的 101 类')
            target_index = names.index(action)
        items = []
        for s, e in segments:
            start_sec, end_sec = float(times[s]), float(times[min(e, len(times) - 1)] + 1 / fps)
            item = {
                'start': round(start_sec, 2), 'end': round(end_sec, 2),
                'duration': round(end_sec - start_sec, 2),
                'actionness': round(float(prob[s:e + 1, 0].mean()), 4),
                'evidence_frame': int(round((s + e) / 2)),
                'evidence_time': round(float(times[min(len(times) - 1, int(round((s + e) / 2)))]), 2),
            }
            if action_model is not None:
                cache_key = (key, int(s), int(e))
                if cache_key not in self._segment_action_cache:
                    clip = read_segment_clip(path, start_sec, end_sec, frames=16, size=224)
                    clip = clip.unsqueeze(0).to(self.device)
                    with torch.inference_mode(), torch.autocast(
                            'cuda' if self.device.type == 'cuda' else 'cpu', dtype=torch.bfloat16):
                        probs = action_model(clip).float().softmax(-1)[0].cpu()
                    self._segment_action_cache[cache_key] = probs
                probs = self._segment_action_cache[cache_key]
                confidence, idx = probs.max(0)
                item['action'] = names[int(idx)]
                item['confidence'] = round(float(confidence), 4)
                if target_index is not None:
                    item['query_action'] = action
                    item['query_confidence'] = round(float(probs[target_index]), 4)
            items.append(item)
        if target_index is not None:
            items = [i for i in items if i.get('query_confidence', 0) >= min_confidence]
            # 查询动作时按目标动作概率排序，取 top_k 个候选事件；输出仍按时间排序。
            items.sort(key=lambda i: i.get('query_confidence', 0), reverse=True)
            items = items[:top_k]
            items.sort(key=lambda i: i['start'])
        else:
            items = items[:max_segments]
        duration = float(times[-1] + 1 / fps) if len(times) else 0.0
        return {
            'tool': 'find_action_events', 'video': str(path),
            'query_action': action, 'duration': round(duration, 2),
            'threshold': threshold, 'events': items,
            'event_count': len(items),
            'note': '粗时间定位 + 动作专家事件检索；区间为近似值，evidence_frame 为 12fps 帧号。',
        }

    # ---------- 工具 4：视频证据汇总 ----------
    def video_evidence(self, videos, tasks=None, top_k=3, threshold=0.6, classify=True):
        """汇总一组视频的动作、方向、事件定位证据，并给出集合统计。"""
        if isinstance(videos, str):
            videos = [videos]
        if not isinstance(videos, list) or not 1 <= len(videos) <= 20:
            raise ToolError('videos 需为 1 到 20 个视频路径的数组')
        tasks = list(tasks) if tasks is not None else ['action', 'direction']
        if not tasks or any(task not in {'action', 'direction', 'events'} for task in tasks):
            raise ToolError('tasks 仅支持 action / direction / events')
        top_k = int(top_k)
        if not 1 <= top_k <= 10:
            raise ToolError('top_k 需在 1 到 10 之间')
        threshold = float(threshold)
        if not 0.05 <= threshold <= 0.95:
            raise ToolError('threshold 需在 0.05 到 0.95 之间')

        items, warnings = [], []
        for raw in videos:
            item = {'video': str(raw), 'video_id': Path(str(raw)).stem}
            try:
                path = _safe_video_path(str(raw))
                item['video'] = str(path)
                item['video_id'] = path.stem
                item['duration'] = _probe_duration(path)
                if 'action' in tasks:
                    out = self.analyze_action(str(path), top_k=top_k)
                    item['action'] = out['prediction']
                    item['action_top_k'] = out['top_k']
                if 'direction' in tasks:
                    out = self.analyze_direction(str(path))
                    item['direction'] = {
                        'label': out['label'],
                        'forward_probability': out['forward_probability'],
                        'reverse_probability': out['reverse_probability'],
                    }
                if 'events' in tasks:
                    out = self.find_action_events(str(path), threshold=threshold, classify=classify)
                    item['events'] = out.get('events', [])
                    item['event_count'] = out.get('event_count', len(item['events']))
                    if not item['events']:
                        warnings.append(f'{path.name} 没有找到置信度足够的事件区间')
            except Exception as exc:
                item['error'] = f'{type(exc).__name__}: {exc}'
                warnings.append(f"{Path(str(raw)).name}: {item['error']}")
            items.append(item)

        aggregate = self._evidence_aggregate(items)
        if aggregate['failed_videos']:
            warnings.append(f"{aggregate['failed_videos']} 个视频分析失败，详见 items.error")
        return {
            'tool': 'video_evidence',
            'videos': [item['video'] for item in items],
            'tasks': tasks,
            'items': items,
            'aggregate': aggregate,
            'warnings': warnings,
            'note': '证据汇总来自自建模型输出；事件区间为粗定位，需要人工复核。',
        }

    def multi_toolbox(self):
        if self._multi is None:
            from multi_action_tools import MultiActionToolbox
            self._multi = MultiActionToolbox(self.device)
        return self._multi

    def detect_multi_actions(self, video: str, threshold: float = 0.2, max_events: int = 20):
        path = _safe_video_path(video)
        if not 0.0 <= float(threshold) <= 1.0:
            raise ToolError('threshold 需在 0 到 1 之间')
        if not 1 <= int(max_events) <= 100:
            raise ToolError('max_events 需在 1 到 100 之间')
        return self.multi_toolbox().detect_multi_actions(path, threshold=threshold, max_events=max_events)

    def multi_action_evidence(self, videos, threshold: float = 0.2, max_events: int = 20):
        if isinstance(videos, str):
            videos = [videos]
        if not isinstance(videos, list) or not 1 <= len(videos) <= 20:
            raise ToolError('videos 需为 1 到 20 个视频路径的数组')
        if not 0.0 <= float(threshold) <= 1.0:
            raise ToolError('threshold 需在 0 到 1 之间')
        if not 1 <= int(max_events) <= 100:
            raise ToolError('max_events 需在 1 到 100 之间')
        paths = [str(_safe_video_path(str(raw))) for raw in videos]
        return self.multi_toolbox().multi_action_evidence(paths, threshold=threshold, max_events=max_events)

    def _evidence_aggregate(self, items):
        ok = [item for item in items if 'error' not in item]
        actions = [item['action']['label'] for item in ok if item.get('action')]
        directions = [item['direction']['label'] for item in ok if item.get('direction')]
        action_conf = [item['action']['confidence'] for item in ok if item.get('action')]
        forward_prob = [item['direction']['forward_probability'] for item in ok if item.get('direction')]
        events = [event for item in ok for event in item.get('events', [])]
        event_conf = [event['confidence'] for event in events if event.get('confidence') is not None]
        event_duration = [event['duration'] for event in events if event.get('duration') is not None]
        durations = [item['duration'] for item in ok if item.get('duration') is not None]
        direction_counts = Counter(directions)
        action_counts = Counter(actions)
        return {
            'video_count': len(items),
            'successful_videos': len(ok),
            'failed_videos': len(items) - len(ok),
            'total_duration_seconds': round(sum(durations), 2) if durations else 0.0,
            'mean_duration_seconds': round(sum(durations) / len(durations), 2) if durations else None,
            'action_distribution': dict(action_counts.most_common()),
            'direction_distribution': {
                '正放': direction_counts.get('正放', 0),
                '倒放': direction_counts.get('倒放', 0),
            },
            'reversed_ratio': round(direction_counts.get('倒放', 0) / len(directions), 4) if directions else None,
            'mean_action_confidence': round(sum(action_conf) / len(action_conf), 4) if action_conf else None,
            'min_action_confidence': round(min(action_conf), 4) if action_conf else None,
            'max_action_confidence': round(max(action_conf), 4) if action_conf else None,
            'mean_forward_probability': round(sum(forward_prob) / len(forward_prob), 4) if forward_prob else None,
            'event_count': len(events),
            'total_event_seconds': round(sum(event_duration), 2) if event_duration else 0.0,
            'mean_event_confidence': round(sum(event_conf) / len(event_conf), 4) if event_conf else None,
        }


# 兼容旧脚本的内部入口已迁移到 video_catalog_query。


# ---------- 工具 schema ----------
TOOL_SCHEMAS = {
    'analyze_action': {
        'description': '识别短视频片段中的动作类别（UCF101 101 类）。返回 top-k 类别和置信度。',
        'parameters': {'type': 'object', 'properties': {
            'video': {'type': 'string', 'description': '视频文件路径'},
            'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 3}},
            'required': ['video'], 'additionalProperties': False},
    },
    'analyze_direction': {
        'description': '判断视频片段是正放还是倒放，返回正放/倒放概率。',
        'parameters': {'type': 'object', 'properties': {
            'video': {'type': 'string', 'description': '视频文件路径'}},
            'required': ['video'], 'additionalProperties': False},
    },
    'find_action_events': {
        'description': '在较长视频中查找动作事件，返回近似时间区间、动作置信度和证据帧；可指定目标动作。',
        'parameters': {'type': 'object', 'properties': {
            'video': {'type': 'string', 'description': '视频文件路径'},
            'action': {'type': 'string', 'description': '可选目标动作类别，如 Diving'},
            'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 20, 'default': 5},
            'threshold': {'type': 'number', 'minimum': 0.05, 'maximum': 0.95, 'default': 0.6},
            'min_seconds': {'type': 'number', 'minimum': 0.1, 'maximum': 30, 'default': 0.67},
            'max_segments': {'type': 'integer', 'minimum': 1, 'maximum': 30, 'default': 8},
            'min_confidence': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.0},
            'classify': {'type': 'boolean', 'default': True}},
            'required': ['video'], 'additionalProperties': False},
    },
    'video_catalog_query': {
        'description': '查询本地视频目录和标注：按数据集、动作、划分、时长、多动作筛选；可随机取样并返回真实视频路径和集合统计。',
        'parameters': {'type': 'object', 'properties': {
            'dataset': {'type': 'string', 'description': 'ucf101 / hmdb51 / multithumos / thumos14'},
            'action': {'type': 'string', 'description': '单个动作类别或关键词'},
            'actions': {'type': 'array', 'items': {'type': 'string'}, 'description': '多个动作类别，要求同时包含'},
            'split': {'type': 'string', 'description': 'train / test / validation'},
            'min_duration': {'type': 'number', 'minimum': 0.0},
            'max_duration': {'type': 'number', 'minimum': 0.0},
            'multi_action': {'type': 'boolean'},
            'limit': {'type': 'integer', 'minimum': 1, 'maximum': 50, 'default': 10},
            'summary_only': {'type': 'boolean', 'default': False},
            'sample': {'type': 'string', 'enum': ['first', 'random'], 'default': 'first'},
            'seed': {'type': 'integer', 'description': '随机取样种子，可选'},
            'available_only': {'type': 'boolean', 'default': False},
            'query': {'type': 'string', 'description': '自然语言查询，可由工具解析'}},
            'required': [], 'additionalProperties': False},
    },
    'detect_multi_actions': {
        'description': '实验性：在长视频中检测 MultiTHUMOS 65 类多动作，返回动作类别、起止时间和置信度；区间需人工复核。',
        'parameters': {'type': 'object', 'properties': {
            'video': {'type': 'string', 'description': '视频文件路径'},
            'threshold': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.2},
            'max_events': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 20}},
            'required': ['video'], 'additionalProperties': False},
    },
    'multi_action_evidence': {
        'description': '实验性：汇总一组视频的 MultiTHUMOS 65 类多动作检测结果和集合统计。',
        'parameters': {'type': 'object', 'properties': {
            'videos': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 20},
            'threshold': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.2},
            'max_events': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 20}},
            'required': ['videos'], 'additionalProperties': False},
    },
    'video_evidence': {
        'description': '汇总一组视频的动作、方向、事件定位证据和集合统计；适合批量素材初筛。',
        'parameters': {'type': 'object', 'properties': {
            'videos': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 20,
                       'description': '1 到 20 个视频路径'},
            'tasks': {'type': 'array', 'items': {'type': 'string',
                      'enum': ['action', 'direction', 'events']}, 'minItems': 1, 'maxItems': 3,
                      'description': '要执行的任务，默认 action 和 direction'},
            'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 3},
            'threshold': {'type': 'number', 'minimum': 0.05, 'maximum': 0.95, 'default': 0.6},
            'classify': {'type': 'boolean', 'default': True}},
            'required': ['videos'], 'additionalProperties': False},
    },
}

TOOL_FUNCTIONS = {
    'analyze_action': lambda box, a: box.analyze_action(**a),
    'analyze_direction': lambda box, a: box.analyze_direction(**a),
    'find_action_events': lambda box, a: box.find_action_events(**a),
    'video_catalog_query': lambda box, a: video_catalog_query(**a),
    'video_evidence': lambda box, a: box.video_evidence(**a),
    'detect_multi_actions': lambda box, a: box.detect_multi_actions(**a),
    'multi_action_evidence': lambda box, a: box.multi_action_evidence(**a),
}


def validate_arguments(name: str, arguments: dict):
    if name not in TOOL_SCHEMAS:
        raise ToolError(f'工具不在白名单：{name}')
    if not isinstance(arguments, dict):
        raise ToolError('工具参数必须是 JSON 对象')
    schema = TOOL_SCHEMAS[name]['parameters']
    for key in schema.get('required', []):
        if key not in arguments:
            raise ToolError(f'缺少参数：{key}')
    for key, value in arguments.items():
        if key not in schema['properties']:
            raise ToolError(f'未知参数：{key}')
        spec = schema['properties'][key]
        if spec.get('type') == 'string' and not isinstance(value, str):
            raise ToolError(f'参数 {key} 应为字符串')
        if spec.get('type') == 'integer' and not isinstance(value, int):
            raise ToolError(f'参数 {key} 应为整数')
        if spec.get('type') == 'number' and not isinstance(value, (int, float)):
            raise ToolError(f'参数 {key} 应为数字')
        if spec.get('type') == 'boolean' and not isinstance(value, bool):
            raise ToolError(f'参数 {key} 应为布尔值')
        if spec.get('type') == 'array':
            if not isinstance(value, list):
                raise ToolError(f'参数 {key} 应为数组')
            if len(value) < spec.get('minItems', 0) or len(value) > spec.get('maxItems', 10**9):
                raise ToolError(f'参数 {key} 数组长度不符合要求')
            item_spec = spec.get('items', {})
            for item in value:
                if item_spec.get('type') == 'string' and not isinstance(item, str):
                    raise ToolError(f'参数 {key} 的元素应为字符串')
                if 'enum' in item_spec and item not in item_spec['enum']:
                    raise ToolError(f'参数 {key} 含不支持的值：{item}')
        if 'enum' in spec and value not in spec['enum']:
            raise ToolError(f'参数 {key} 含不支持的值：{value}')
    return arguments


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='视频分析工具自检')
    parser.add_argument('--video', default='data/UCF-101/Diving/v_Diving_g01_c01.avi')
    args = parser.parse_args()
    box = VideoToolbox()
    print(json.dumps(box.analyze_action(args.video), ensure_ascii=False, indent=2))
    print(json.dumps(box.analyze_direction(args.video), ensure_ascii=False, indent=2))
    print(json.dumps(video_catalog_query(action='Diving', dataset='ucf101'), ensure_ascii=False, indent=2))
    print(json.dumps(video_catalog_query(action='Diving', dataset='ucf101', sample='random', limit=1),
                     ensure_ascii=False, indent=2))
