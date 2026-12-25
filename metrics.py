"""报告中的准确率、F1 和论文参考值均为百分数。"""

import json

import torch

TASKS = ('action', 'direction', 'speed')


def percent(correct):
    return round(100 * correct.float().mean().item(), 2) if correct.numel() else None


def summarize(pred, truth, classes):
    # 每行对应一个片段，三列依次为动作、方向、速度。-1 表示外测动作未映射。
    correct = pred == truth
    mapped = truth[:, 0] >= 0
    normal = (truth[:, 1] == 0) & (truth[:, 2] == 1)
    result = {
        'clips': len(truth), 'mapped_clips': int(mapped.sum()),
        'joint': percent(correct[mapped].all(1)),
        'action_normal': percent(correct[normal & mapped, 0]),
        'direction_1x': percent(correct[truth[:, 2] == 1, 1]),
        'speed_forward': percent(correct[truth[:, 1] == 0, 2]),
    }
    for i, (name, n) in enumerate(zip(TASKS, (classes, 2, 3))):
        valid = truth[:, i] >= 0
        result[name] = percent(correct[valid, i])
        bins = truth[valid, i] * n + pred[valid, i]
        matrix = torch.bincount(bins, minlength=n*n).view(n, n)
        support = matrix.sum(1)
        f1 = 2 * matrix.diag() / (support + matrix.sum(0)).clamp_min(1)
        result[name + '_f1'] = percent(f1[support > 0])
        result[name + '_confusion'] = matrix.tolist()
    return result


def compare(test):
    # 只把条件最接近的切片并列展示。协议不同，不能据此声称复现或超过原文。
    return [
        {'task': '动作 Top-1（正放 1×）', 'ours': test['action_normal'],
         'paper': 'TSM 表 1', 'reference': {'TSN': 91.7, 'TSM': 95.9},
         'protocol': f"论文为 UCF101 全类别动作识别；本项目取 {test['windows']} 个时间窗口，联合训练。"},
        {'task': '方向（1×）', 'ours': test['direction_1x'],
         'paper': 'Learning and Using the Arrow of Time 表 1', 'reference': {'T-CAM': 75.0},
         'protocol': '论文为 UCF101 可稳定子集、稳像后光流；本项目为未稳像 RGB。'},
        {'task': '速度（正放三档）', 'ours': test['speed_forward'],
         'paper': 'PRP 表 1', 'reference': {'DP': 80.1},
         'protocol': '论文为 UCF101 split 1 的帧间隔 1/2/4；本项目按时间采样 0.5/1/2×。'},
    ]


def suggest(train, val, config):
    # 只依据验证集给出下一次实验的建议，测试集不参与调参。
    if config['smoke']:
        return ['小样本只验证流程，不据此调参。']
    tips = []
    if train['action'] - val['action'] > 10:
        tips.append('训练与验证动作准确率差距超过 10 个百分点：先将骨干学习率减半，检查过拟合。')
    else:
        tips.append('保持数据划分和骨干学习率不变，对比当前分类头学习率与其一半。')
    if val['direction'] <= 55:
        tips.append('方向接近随机：先用同一片段正反序检查预测，再对比 mean、tsm 和 tsm-conv 三种结构。')
    if val['speed'] < 60:
        tips.append('速度三分类偏弱：检查速度混淆矩阵；尝试同源多速配对采样，或单独提高速度损失权重。')
    if config['arch'] in ('mean', 'tsm'):
        tips.append('保留逐帧特征，切换到 --arch tsm-conv，比较时序卷积对方向和速度的贡献。')
    elif config['frames'] == 8:
        tips.append('对比 8 帧和 16 帧的时序感受野，固定共同可用的视频集合，显存不足时减半批量。')
    else:
        tips.append('使用 --arch tsm 去掉时序卷积，确认该分支是否提高方向和速度准确率。')
    return tips


def report(path, writer, checkpoint, test, external):
    cfg = checkpoint['config']
    result = {key: checkpoint[key] for key in ('config', 'names', 'epoch', 'train', 'val')}
    result['test'] = test
    result['dataset'] = 'HMDB51 split 1' if external else f"UCF101 split {cfg['split']}"
    result['advice'] = suggest(checkpoint['train'], checkpoint['val'], cfg)
    lines = []
    if not external:
        result['comparison'] = compare(test)
        prefix = '冒烟测试，不作成绩。' if cfg['smoke'] else ''
        lines.append(f"{prefix}{cfg['classes']} 类，{result['dataset']}。仅作参考，评测协议不同。")
        for item in result['comparison']:
            refs = ' / '.join(f'{k} {v}%' for k, v in item['reference'].items())
            lines.append(f"{item['task']}：本次 {item['ours']}%；{item['paper']} {refs}。{item['protocol']}")
    lines.extend(result['advice'])
    writer.add_text('hmdb/report' if external else 'test/report', '\n\n'.join(lines), checkpoint['epoch'])
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(f"{result['dataset']} | 动作 {test['action']}  方向 {test['direction']}  速度 {test['speed']} (%) | {path}")
