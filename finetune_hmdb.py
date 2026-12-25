"""用 HMDB51 官方 split1 训练视频微调动作专家，保留 HMDB51 测试集独立评估。"""

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from clips import hmdb_test, hmdb_train, ucf_split
from experts import Expert, make_loader, run_epoch, task_classes

INIT = Path('runs/experts/full-20261219-154014/action/best.pt')


def split_hmdb(entries, per_class_val=10, seed=42):
    """按类别从 HMDB51 训练集划出验证视频，绝不使用 test_split1。"""
    groups = defaultdict(list)
    for path, label in entries:
        if label >= 0:
            groups[label].append((path, label))
    rng = random.Random(seed)
    train, val = [], []
    for label in sorted(groups):
        items = sorted(groups[label])
        rng.shuffle(items)
        n = min(per_class_val, max(0, len(items) // 5))
        val.extend(items[:n])
        train.extend(items[n:])
    return train, val


def make_args(**overrides):
    values = dict(
        task='action', classes=101, split=1, frames=16, size=224, batch=8, workers=4,
        epochs=6, lr=2e-4, backbone_lr=2e-5, paired='direction', matched=True,
        speed_jitter=True, multiscale_crop=False, domain_augment=False, multi_window=1,
        hmdb_train=True, speed_head='standard', motion_multiscale=False, head_mlp=False,
        flow=False, flow_size=224, time_varying=False, per_frame_crop=False,
        equivariance_weight=0.0, ordinal_weight=0.0, smoke=False, evaluate=None,
        windows=1, both_windows=False, hmdb=True,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def eval_entries(model, entries, args, windows=1):
    loader = make_loader(entries, args, windows=windows)
    return run_epoch(model, loader, args, windows=windows)


def save_result(path, checkpoint, dataset, stats):
    result = {
        'task': 'action', 'dataset': dataset, 'epoch': checkpoint['epoch'],
        'config': checkpoint['config'], 'names': checkpoint['names'], 'metrics': stats,
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


def evaluate_best(path, outdir, args, names, ucf_val, ucf_test, hmdb_eval):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = Expert('action', checkpoint['config']['classes'], checkpoint['config']['frames'],
                   weights=None, head_mlp=checkpoint['config'].get('head_mlp', False))
    model.load_state_dict(checkpoint['model'])
    model.cuda()
    eval_args = make_args(epochs=args.epochs, batch=(48 if not args.smoke else args.batch),
                          workers=(0 if args.smoke else args.workers), smoke=args.smoke)
    for windows, subdir in ((1, outdir), (3, outdir / 'windows-3')):
        subdir.mkdir(parents=True, exist_ok=True)
        for dataset, entries in (('val', ucf_val), ('test', ucf_test), ('hmdb', hmdb_eval)):
            try:
                stats = eval_entries(model, entries, eval_args, windows=windows)
            except ValueError as exc:
                print(f'{dataset} {windows}w | 跳过: {exc}', flush=True)
                continue
            save_result(subdir / f'{dataset}.json', checkpoint, dataset, stats)
            print(f'{dataset} {windows}w | acc {stats["accuracy"]}% | valid {stats["valid_clips"]}/{stats["clips"]}',
                  flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--init', type=Path, default=INIT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--backbone-lr', type=float, default=2e-5)
    parser.add_argument('--per-class-val', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
        args.workers = 0

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    names, ucf_train, ucf_val, ucf_test = ucf_split(101, 1)
    hmdb_entries = hmdb_train(names)
    hmdb_train_part, hmdb_val = split_hmdb(hmdb_entries, args.per_class_val, args.seed)
    hmdb_eval = [(p, label) for p, label in hmdb_test(names) if label >= 0]
    if args.smoke:
        ucf_train = ucf_train[:8]
        ucf_val = ucf_val[:4]
        ucf_test = ucf_test[:4]
        hmdb_train_part = hmdb_train_part[:8]
        hmdb_val = hmdb_val[:4]
        hmdb_eval = hmdb_eval[:40]
    print(f'UCF train {len(ucf_train)} | HMDB train {len(hmdb_train_part)} | '
          f'UCF val {len(ucf_val)} | HMDB val {len(hmdb_val)} | HMDB test {len(hmdb_eval)}', flush=True)

    ckpt = torch.load(args.init, map_location='cpu', weights_only=True)
    old_config = argparse.Namespace(**ckpt['config'])
    model = Expert('action', task_classes(old_config), old_config.frames, weights=None,
                   head_mlp=getattr(old_config, 'head_mlp', False)).cuda()
    model.load_state_dict(ckpt['model'])
    model.backbone.requires_grad_(False)
    model.backbone.layer3.requires_grad_(True)
    model.backbone.layer4.requires_grad_(True)
    head_params = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'name': 'backbone', 'params': backbone_params, 'lr': args.backbone_lr},
        {'name': 'head', 'params': head_params, 'lr': args.lr},
    ], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    train_entries = ucf_train + hmdb_train_part
    outdir = args.output or Path('runs/experts') / f'action-hmdb-{datetime.now():%Y%m%d-%H%M%S}'
    outdir.mkdir(parents=True, exist_ok=False)
    train_args = make_args(epochs=args.epochs, batch=args.batch, workers=args.workers,
                           lr=args.lr, backbone_lr=args.backbone_lr, smoke=args.smoke)
    eval_args = argparse.Namespace(**vars(train_args))
    eval_args.batch = 48 if not args.smoke else args.batch
    eval_args.smoke = args.smoke
    train_loader = make_loader(train_entries, train_args, training=True)
    best_score = -1.0
    best_path = outdir / 'best.pt'
    for epoch in range(1, args.epochs + 1):
        train_stats = run_epoch(model, train_loader, train_args, optimizer)
        ucf_stats = eval_entries(model, ucf_val, eval_args)
        hmdb_stats = eval_entries(model, hmdb_val, eval_args)
        score = ucf_stats['accuracy'] + hmdb_stats['accuracy']
        print(f'{epoch:02}/{args.epochs} | loss {train_stats["loss"]:.4f} | '
              f'UCF val {ucf_stats["accuracy"]}% | HMDB val {hmdb_stats["accuracy"]}%', flush=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(train_args).items()}
        payload = {
            'model': model.state_dict(), 'config': config, 'names': names,
            'task': 'action', 'epoch': epoch, 'train': train_stats,
            'ucf_val': ucf_stats, 'hmdb_val': hmdb_stats,
        }
        torch.save(payload, outdir / 'last.pt')
        if score > best_score:
            best_score = score
            torch.save(payload, best_path)
        schedule.step()

    print(f'best checkpoint: {best_path}', flush=True)
    evaluate_best(best_path, outdir, args, names, ucf_val, ucf_test, hmdb_eval)
    print(f'完成:{outdir}', flush=True)


if __name__ == '__main__':
    main()
