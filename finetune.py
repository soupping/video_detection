"""pixi run finetune --t2 runs/.../T2-jitter --r0 runs/.../R0-base"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from ablate import record, three_windows
from train import run, validation_mean


VARIANTS = {
    'F0-control': {},
    'F1-crop': {'multiscale_crop': True},
    'F2-lags': {'speed_head': 'multiscale'},
    'F3-max': {'speed_head': 'max-pool'},
}


def checkpoint_info(directory):
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True, mmap=True)
    return checkpoint['config'], validation_mean(checkpoint['val'])


def choose_seed(t2, r0):
    candidates = {directory: checkpoint_info(directory) for directory in (t2, r0)}
    source = max(candidates, key=lambda d: candidates[d][1])
    expected = dict(classes=101, split=1, arch='absolute', frames=16, size=224,
                    matched=True, speed_jitter=True, paired='direction', smoke=False)
    for directory, (cfg, score) in candidates.items():
        if any(cfg[k] != v for k, v in expected.items()) or cfg.get('speed_head', 'standard') != 'standard':
            raise ValueError(f'{directory} 不是相同评估设置下的 T2/R0 权重')
        print(f'候选 {directory} | 验证均分 {score:.3f}%', flush=True)
    config, score = candidates[source]
    config = dict(config, init_from=str(source / 'best.pt'), batch=8, epochs=8,
                  backbone_lr=1e-5, lr=5e-5, direction_lr=1e-5, speed_lr=1e-4,
                  speed_head='standard', multiscale_crop=False, windows=1, hmdb=True, evaluate=None)
    return config, score


def combination(scores):
    # 与等轮数、同起点的 F0 比较。两个速度改动可同时生效。
    gains = {k for k in VARIANTS if scores[k] > scores['F0-control']}
    if not gains:
        return None
    head = 'multiscale' if 'F2-lags' in gains else 'standard'
    if 'F3-max' in gains:
        head = 'multiscale-max' if head == 'multiscale' else 'max-pool'
    return dict(multiscale_crop='F1-crop' in gains, speed_head=head)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--t2', type=Path, required=True)
    parser.add_argument('--r0', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='每组仅运行一轮小样本流程，结果不作成绩')
    args = parser.parse_args()
    base, initial = choose_seed(args.t2, args.r0)
    tag = 'smoke-finetune' if args.smoke else 'finetune'
    root = Path('runs') / f'{tag}-{datetime.now():%Y%m%d-%H%M%S}'
    root.mkdir(parents=True)
    print(f"微调起点 {base['init_from']} | Batch 8 | {root}", flush=True)
    rows, scores = {}, {}

    def experiment(name, changes, epochs):
        config = dict(base, **changes, epochs=1 if args.smoke else epochs, smoke=args.smoke)
        directory = root / name
        print(f'开始 {directory} | {changes}', flush=True)
        run(argparse.Namespace(**config), directory)
        reference = 'F0-control' if name != 'F0-control' else None
        record(root, rows, directory, name, reference)
        _, scores[name] = checkpoint_info(directory)
        multi = directory / 'windows-3'
        three_windows(config, directory / 'best.pt', multi)
        record(root, rows, multi, name + '-3w', reference + '-3w' if reference else None)
        print(f'完成 {name} | 验证均分 {scores[name]:.3f}% | {root}/results.csv', flush=True)

    for name, changes in VARIANTS.items():
        experiment(name, changes, 8)
    changes = combination(scores)
    if changes is not None:
        experiment('F4-combined', changes, 10)
    else:
        print('无单项超过 F0，不叠加无收益改动。', flush=True)

    if not args.smoke:
        candidates = {base['init_from']: initial}
        candidates.update({str(root / name / 'best.pt'): score for name, score in scores.items()})
        best = max(candidates, key=candidates.get)
        selection = dict(start=base['init_from'], val_mean=candidates, best=best)
        (root / 'selection.json').write_text(json.dumps(selection, indent=2) + '\n')
        print(f'最终权重 {best} | 验证均分 {candidates[best]:.3f}%', flush=True)


if __name__ == '__main__':
    main()
