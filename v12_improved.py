"""V12-D 之上的两项改进：短动作查询分支、类别条件查询与类别均衡损失。"""
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from v12_detector import Block, Layer, endpoints


class DetectorPlus(nn.Module):
    def __init__(self, stage):
        super().__init__()
        if stage not in ('F', 'G', 'H'):
            raise ValueError(stage)
        self.stage = stage
        self.short_branch = stage in ('F', 'H')
        self.class_branch = stage in ('G', 'H')
        self.base_queries = 150
        self.short_queries = 64 if self.short_branch else 0
        self.queries = self.base_queries + self.short_queries
        self.project = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.encoder = nn.ModuleList(Block(256, False) for _ in range(3))
        self.proposal = nn.Linear(256, 67)
        self.layers = nn.ModuleList(Layer(True) for _ in range(4))
        self.exchange = None
        self.content = nn.Embedding(self.queries, 256)
        self.positions = nn.Parameter(torch.logit((torch.arange(self.queries) + .5) / self.queries))
        self.width = nn.Parameter(torch.full((self.queries,), -2.5))
        if self.short_branch:
            # 短查询使用更窄的初始时间尺度，覆盖 0.2~1 秒动作。
            self.width.data[self.base_queries:] = -4.2
            self.positions.data[self.base_queries:] = torch.logit(
                (torch.arange(self.short_queries) + .5) / self.short_queries
            )
            nn.init.normal_(self.content.weight[self.base_queries:], std=.02)
        if self.class_branch:
            self.class_embed = nn.Embedding(65, 256)
            nn.init.normal_(self.class_embed.weight, std=.02)
            self.register_buffer('query_class', torch.arange(self.queries) % 65)
        for head in [self.proposal] + [layer.cls for layer in self.layers]:
            nn.init.constant_(head.bias[:65], -4.6)

    def forward(self, x):
        h = self.project(x)
        anchors = (torch.arange(len(x), device=x.device) + .5) / len(x)
        for layer in self.encoder:
            h = layer(h, h, anchors, torch.full_like(anchors, 8 / len(x)))
        scores, dist = self.proposal(h).split([65, 2], -1)
        spans = (anchors[:, None] + F.softplus(dist) * x.new_tensor([-8, 8]) / len(x)).clamp(0, 1)
        results = [(scores, spans)]
        q, span = self._initialize(h, scores, spans)
        for i, layer in enumerate(self.layers):
            if self.exchange is not None:
                q = q + self.exchange[i](q)
            q, cls, span = layer(q, h, span)
            results.append((cls, span))
            span = span.detach()
        return results

    def _initialize(self, h, scores, spans):
        n = min(self.queries, len(h))
        idx = torch.linspace(0, self.queries - 1, n, device=h.device).round().long()
        q = self.content(idx)
        if self.class_branch:
            q = q + self.class_embed(self.query_class[idx])
        span = endpoints(self.positions[idx].sigmoid(), self.width[idx].sigmoid())
        return q, span

    def loss(self, outputs, labels, truth, seconds, class_weights=None, short_weight=0.0):
        total = 0
        short_truth = (truth[:, 1] - truth[:, 0]) * seconds < 1.0
        for logits, spans in outputs:
            p = logits.sigmoid()
            pos = .25 * (1 - p).square() * F.softplus(-logits)
            neg = .75 * p.square() * F.softplus(logits)
            term = 6 * neg.sum()
            if len(labels):
                a, b = spans.T[:, :, None]
                c, d = truth.T
                iou = (torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0) / \
                      (torch.maximum(b, d) - torch.minimum(a, c)).clamp_min(1e-7)
                if class_weights is not None:
                    cw = class_weights[labels]
                    pos_cost = pos[:, labels] * cw[None]
                    neg_cost = neg[:, labels]
                else:
                    pos_cost = pos[:, labels]
                    neg_cost = neg[:, labels]
                cost = 6 * (pos_cost - neg_cost) + 5 * torch.cdist(spans, truth, p=1) + 2 * (1 - iou)
                r, t = linear_sum_assignment(cost.detach().cpu().numpy())
                term = term + 6 * (pos_cost[r, t] - neg_cost[r, t]).sum()
                term = term + 5 * (1 - iou[r, t]).sum()
                if short_weight > 0 and short_truth[t].any():
                    mask = short_truth[t]
                    # 只增加短动作正样本的 focal 项，避免 pos-neg 为负时产生负损失。
                    term = term + short_weight * 6 * pos_cost[r, t][mask].sum()
                    term = term + short_weight * 5 * (1 - iou[r, t])[mask].sum()
            total = total + term / max(1, len(labels))
        return total / len(outputs)


def initialize_from_d(model, path):
    """V12-D 权重迁移；新增查询和类别嵌入保持独立初始化。"""
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    src = ckpt['model']
    dst = model.state_dict()
    for key, value in src.items():
        if key == 'content.weight':
            dst[key][:150] = value
        elif key in ('positions', 'width'):
            dst[key][:150] = value
        elif key in dst:
            dst[key] = value
    model.load_state_dict(dst)
    return model
