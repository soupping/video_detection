"""pixi run ablate --baseline runs/已有的101类基线目录；不指定则重训基线。"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from network import STAGES
from train import DEFAULT_BATCH, run


def plan():
    yield '00-baseline', 'tsm-conv', 1e-3, False
    for index, arch in enumerate(STAGES, 1):
        label = 'head-lr' if index == 1 else arch
        yield f'{index:02}-{label}', arch, 3e-4, False
    yield '08-paired', 'three-heads', 3e-4, 'direction'


def experiments(args):
    if args.refine:
        base = dict(frames=16, batch=DEFAULT_BATCH, paired='direction', matched=True, speed_jitter=True)
        yield 'R0-base', None, base
        yield 'R1-crop', 'R0-base', dict(base, multiscale_crop=True)
        yield 'R2-lags', 'R0-base', dict(base, speed_head='multiscale')
        yield 'R3-max', 'R0-base', dict(base, speed_head='max-pool')
    elif args.sampling:
        # D1 的同速正反配对。前三组独立训练，最后一组只切换推理窗口。
        base = dict(paired='direction', matched=True)
        yield 'T0-8f', None, base
        yield 'T1-16f', 'T0-8f', dict(base, frames=16)
        jitter = dict(base, frames=16, speed_jitter=True)
        yield 'T2-jitter', 'T1-16f', jitter
        yield 'T3-windows', 'T2-jitter', dict(jitter, windows=3)
    elif args.temporal:
        yield 'C0-random', None, dict(paired='random')
        for prefix, task in [('S', 'speed'), ('D', 'direction')]:
            pair = f'{prefix}1-{task}-pair'
            yield pair, 'C0-random', dict(paired=task)
            yield f'{prefix}2-{task}-rank', pair, dict(paired=task, rank_weight=0.1)
    else:
        previous = None
        for name, arch, lr, paired in plan():
            yield name, previous, dict(arch=arch, lr=lr, paired=paired)
            previous = name


def summarize(directory, name, previous):
    row = {'stage': name, 'directory': str(directory), 'reference': previous['stage'] if previous else ''}
    for dataset, filename in [('ucf', 'test.json'), ('hmdb', 'hmdb.json')]:
        result = json.loads((directory / filename).read_text())
        row['epoch'] = result['epoch']
        row['val_mean'] = round(sum(result['val'][k] for k in ('action', 'direction', 'speed')) / 3, 2)
        test = result['test']
        row['frames'] = result['config']['frames']
        row['batch'] = result['config']['batch']
        row['multiscale_crop'] = result['config'].get('multiscale_crop', False)
        row['speed_head'] = result['config'].get('speed_head', 'standard')
        row['speed_jitter'] = result['config'].get('speed_jitter', False)
        row['windows'] = test.get('windows', 1)
        row[f'{dataset}_clips'] = test['clips']
        row[f'{dataset}_mapped'] = test['mapped_clips']
        for task in ('action', 'direction', 'speed', 'joint', 'direction_both', 'speed_1x_recall'):
            if task not in test:
                row[f'{dataset}_{task}'] = row[f'{dataset}_{task}_delta_pp'] = ''
                continue
            key = f'{dataset}_{task}'
            row[key] = test[task]
            row[key + '_delta_pp'] = round(test[task] - previous[key], 2) if previous and previous[key] != '' else ''
    return row


def three_windows(config, checkpoint, directory):
    print(f'三窗口评估 {directory} | 复用 {checkpoint}', flush=True)
    for external in (False, True):
        run(argparse.Namespace(**dict(config, evaluate=checkpoint, hmdb=external, windows=3)), directory)


def record(root, rows, directory, name, reference):
    previous = rows[reference] if reference else None
    row = summarize(directory, name, previous)
    if previous:
        for key in ('ucf_clips', 'hmdb_clips', 'hmdb_mapped'):
            if row[key] != previous[key]:
                raise ValueError(f'{name} 与 {reference} 的 {key} 不匹配')
    rows[name] = row
    with (root / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerows(rows.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--baseline', type=Path, help='复用同配置、已完成两套测试的原版实验')
    mode.add_argument('--temporal', action='store_true', help='以 absolute 结构做同源配对与排序消融')
    mode.add_argument('--sampling', action='store_true', help='D1 帧数、时间增强、三窗口推理消融')
    mode.add_argument('--refine', action='store_true', help='独立消融裁剪尺度、时间差分和空间池化')
    parser.add_argument('--batch', type=int, help='统一覆盖本轮所有组的每批源视频数')
    parser.add_argument('--smoke', action='store_true', help='每组仅验证少量视频和一轮训练')
    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error('--batch 必须为正数')
    tag = next((mode for mode in ('refine', 'sampling', 'temporal') if getattr(args, mode)), 'ablation')
    if args.smoke:
        tag = 'smoke-' + tag
    root = Path('runs') / f'{tag}-{datetime.now():%Y%m%d-%H%M%S}'
    root.mkdir(parents=True)
    rows = {}
    for name, reference, changes in experiments(args):
        config = dict(classes=101, split=1, frames=8, size=224, batch=4, epochs=1 if args.smoke else 25,
                      workers=4, backbone_lr=1e-4, direction_weight=0.5, speed_weight=0.5,
                      arch='absolute', lr=3e-4, rank_weight=0.0, matched=False, speed_jitter=False,
                      multiscale_crop=False, speed_head='standard', windows=1,
                      smoke=args.smoke, hmdb=True, evaluate=None)
        config.update(changes)
        if args.batch is not None:
            config['batch'] = args.batch
        directory = root / name
        if not rows and args.baseline:
            directory = args.baseline
            for filename in ('test.json', 'hmdb.json'):
                saved = json.loads((directory / filename).read_text())['config']
                for key, value in config.items():
                    default = {'windows': 1, 'speed_head': 'standard'}.get(key, False)
                    if key != 'hmdb' and saved.get(key, default) != value:
                        raise ValueError(f'基线配置不同：{key}')
        elif config['windows'] > 1:
            three_windows(config, root / reference / 'best.pt', directory)
        else:
            print(f'开始 {directory}', flush=True)
            run(argparse.Namespace(**config), directory)
        record(root, rows, directory, name, reference)
        if args.refine:
            multi = directory / 'windows-3'
            three_windows(config, directory / 'best.pt', multi)
            record(root, rows, multi, name + '-3w', reference + '-3w' if reference else None)
        print(f'完成 {name} | {root}/results.csv', flush=True)


if __name__ == '__main__':
    main()
