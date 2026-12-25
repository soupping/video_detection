"""Experimental MultiTHUMOS 65-class multi-action detection service.

This is intentionally separate from the stable UCF101/HMDB51 action and
direction tools. It loads V22-F100 and the frozen V21-F feature adapter.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from localize_v12plus import ROOT
from localize_v17 import split_i3d, stream
from localize_v21 import extract
from v12_streams import backbones
from v15_dense import Dense
from v21_features import Arm, TemporalHead
from v22_queries import STAGES, Dynamic
import localize_v15 as v15

MODEL_DIR = Path.home() / '.cache/videosense-v12/v22-20261224-224524/F100'
V21_DIR = Path.home() / '.cache/videosense-v12/v21-20261224-190343'
V21_F_CKPT = V21_DIR / 'F.pt'
V21_POOLED = V21_DIR / 'pooled-F'
V21_DENSE = V21_DIR / 'F' / 'detector.pt'
FEATURE_CACHE = ROOT / 'service-features'
CLASS_LIST = Path('data/MultiTHUMOS/multithumos/class_list.txt')
DEFAULT_THRESHOLD = 0.2
DEFAULT_MAX_EVENTS = 20


def _class_names():
    names = []
    for line in CLASS_LIST.read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            names.append(parts[1])
    return names


class MultiActionToolbox:
    """Lazy-load V22-F100 and its V21-F feature extractor."""

    def __init__(self, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self._models = None
        self._arm = None
        self._prefixes = None
        self._feature_cache = {}
        self._names = None

    def names(self):
        if self._names is None:
            self._names = _class_names()
        return self._names

    def _load_models(self):
        if self._models is not None:
            return self._models
        if not MODEL_DIR.exists():
            raise FileNotFoundError(f'多动作模型目录不存在：{MODEL_DIR}')
        query = Dynamic(STAGES['F100']).to(self.device).eval()
        query.load_state_dict(torch.load(MODEL_DIR / 'query.pt', map_location='cpu', weights_only=True))
        quality = v15.Quality().to(self.device).eval()
        quality.load_state_dict(torch.load(MODEL_DIR / 'quality.pt', map_location='cpu', weights_only=True))
        refine = v15.Refine().to(self.device).eval()
        refine.load_state_dict(torch.load(MODEL_DIR / 'refine.pt', map_location='cpu', weights_only=True))
        dense = Dense().to(self.device).eval()
        dense.load_state_dict(torch.load(V21_DENSE, map_location='cpu', weights_only=True))
        dense_refine = v15.Refine().to(self.device).eval()
        dense_refine.load_state_dict(torch.load(MODEL_DIR / 'dense-refine.pt', map_location='cpu', weights_only=True))
        joint_quality = v15.Quality().to(self.device).eval()
        joint_quality.load_state_dict(torch.load(MODEL_DIR / 'joint-quality.pt', map_location='cpu', weights_only=True))
        self._models = [query, quality, refine, dense, dense_refine, joint_quality]
        return self._models

    def _load_feature_arm(self):
        if self._arm is not None:
            return
        if not V21_F_CKPT.exists():
            raise FileNotFoundError(f'V21-F 特征适配器不存在：{V21_F_CKPT}')
        prefixes, tails = split_i3d(backbones())
        head = TemporalHead().to(self.device)
        arm = Arm('F', tails, head)
        state = torch.load(V21_F_CKPT, map_location='cpu', weights_only=True)
        arm.head.load_state_dict(state['head'])
        arm.tails.load_state_dict(state['tails'])
        arm.head.eval()
        self._prefixes = prefixes
        self._arm = arm

    def _cached_features(self, path: Path):
        # Existing V22 validation caches are named <video>-64.pt or <video>-16.pt.
        for suffix in ('-64', '-16', ''):
            candidate = V21_POOLED / f'{path.stem}{suffix}.pt'
            if candidate.exists():
                return torch.load(candidate, map_location='cpu', weights_only=True, mmap=True)
        return None

    @torch.no_grad()
    def features(self, path: Path):
        key = str(path.resolve())
        if key in self._feature_cache:
            return self._feature_cache[key]
        cached = self._cached_features(path)
        if cached is not None:
            self._feature_cache[key] = cached
            return cached
        FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
        fingerprint = f'{path.stem}-{path.stat().st_mtime_ns}'
        cache_file = FEATURE_CACHE / f'{fingerprint}.pt'
        if cache_file.exists():
            data = torch.load(cache_file, map_location='cpu', weights_only=True, mmap=True)
            self._feature_cache[key] = data
            return data
        self._load_feature_arm()
        with TemporaryDirectory(dir=ROOT) as tmp:
            source = stream([fingerprint], self._prefixes, Path(tmp), None,
                            paths={fingerprint: path})
            result = extract([self._arm], source, 16)
            data = result['F'][fingerprint]
        torch.save(data, cache_file)
        self._feature_cache[key] = data
        return data

    @torch.no_grad()
    def detect_multi_actions(self, video, threshold=DEFAULT_THRESHOLD,
                             max_events=DEFAULT_MAX_EVENTS):
        path = Path(video).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'视频不存在：{path}')
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError('threshold 需在 0 到 1 之间')
        max_events = int(max_events)
        if not 1 <= max_events <= 100:
            raise ValueError('max_events 需在 1 到 100 之间')
        features, step, duration = self.features(path)
        models = self._load_models()
        pool, n, ranker = v15.pool_for('E', models, (features, step, duration))
        events = v15.decode(pool, (models[2], models[4]), n, ranker)
        events = [e for e in events if e['score'] >= threshold]
        events.sort(key=lambda e: e['score'], reverse=True)
        events = events[:max_events]
        names = self.names()
        result = []
        for e in events:
            result.append({
                'action': names[int(e['class_id'])],
                'class_id': int(e['class_id']),
                'start': round(float(e['start']), 2),
                'end': round(float(e['end']), 2),
                'confidence': round(float(min(1.0, max(0.0, e['score']))), 4),
            })
        result.sort(key=lambda e: (e['start'], -e['confidence']))
        return {
            'tool': 'detect_multi_actions',
            'experimental': True,
            'model': 'V22-F100',
            'dataset': 'MultiTHUMOS',
            'classes': len(names),
            'video': str(path),
            'duration': round(float(duration), 2),
            'threshold': threshold,
            'events': result,
            'event_count': len(result),
            'note': '实验性功能：MultiTHUMOS 65 类多动作检测，基于验证集开发，区间和类别需人工复核。',
        }

    def multi_action_evidence(self, videos, threshold=DEFAULT_THRESHOLD,
                              max_events=DEFAULT_MAX_EVENTS):
        if isinstance(videos, str):
            videos = [videos]
        if not isinstance(videos, list) or not 1 <= len(videos) <= 20:
            raise ValueError('videos 需为 1 到 20 个视频路径的数组')
        items, warnings = [], []
        action_counts = Counter()
        total_events = 0
        total_event_seconds = 0.0
        confidences = []
        durations = []
        for raw in videos:
            item = {'video': str(raw), 'video_id': Path(str(raw)).stem}
            try:
                out = self.detect_multi_actions(raw, threshold=threshold, max_events=max_events)
                item.update({'video': out['video'], 'duration': out['duration'],
                             'events': out['events'], 'event_count': out['event_count']})
                for event in out['events']:
                    action_counts[event['action']] += 1
                    total_event_seconds += event['end'] - event['start']
                    confidences.append(event['confidence'])
                total_events += out['event_count']
                durations.append(out['duration'])
            except Exception as exc:
                item['error'] = f'{type(exc).__name__}: {exc}'
                warnings.append(f"{Path(str(raw)).name}: {item['error']}")
            items.append(item)
        ok = [item for item in items if 'error' not in item]
        aggregate = {
            'video_count': len(items),
            'successful_videos': len(ok),
            'failed_videos': len(items) - len(ok),
            'total_duration_seconds': round(sum(durations), 2) if durations else 0.0,
            'event_count': total_events,
            'total_event_seconds': round(total_event_seconds, 2),
            'mean_event_confidence': round(sum(confidences) / len(confidences), 4) if confidences else None,
            'action_distribution': dict(action_counts.most_common()),
        }
        return {
            'tool': 'multi_action_evidence',
            'experimental': True,
            'model': 'V22-F100',
            'dataset': 'MultiTHUMOS',
            'videos': [item['video'] for item in items],
            'items': items,
            'aggregate': aggregate,
            'warnings': warnings,
            'note': '实验性功能：MultiTHUMOS 65 类多动作检测结果统计，需人工复核。',
        }
