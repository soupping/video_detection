"""Independent candidate selectors on frozen V15-E features."""
import torch
from torch import nn
import torch.nn.functional as F


def iou(x,y):
    left = torch.maximum(x[...,0],y[...,0])
    right = torch.minimum(x[...,1],y[...,1])
    width = torch.maximum(x[...,1],y[...,1])-torch.minimum(x[...,0],y[...,0])
    return (right-left).clamp_min(0)/width.clamp_min(1e-7)


def neighbors(span, label, score):
    # Restrict attention to overlapping same-class proposals near the center.
    center = span.mean(1)
    order = torch.argsort(center+label*(center.max()+1))
    offsets = torch.arange(-24,25,device=span.device)
    locations = torch.arange(len(span),device=span.device)[:,None]+offsets
    valid = (locations>=0)&(locations<len(span))&(offsets!=0)
    j = order[locations.clamp(0,len(span)-1)]
    overlap = iou(span[order,None],span[j])
    valid &= (label[order,None]==label[j])&(overlap>=.3)
    key = (overlap+.25*score[j]).masked_fill(~valid,-1)
    values,ix = key.topk(8,dim=1)
    result = torch.where(values>=0,j.gather(1,ix),order[:,None])
    return result[order.argsort()]


def supervise(span,label,truth):
    # Instance IDs are video-local. Background must never form a positive pair.
    assignment = torch.full_like(label,-1)
    error = torch.zeros_like(span)
    best = torch.zeros_like(span[:,0])
    for c in label.unique().tolist():
        refs = [(j,a,b) for j,(k,_,_,a,b) in enumerate(truth) if k==c]
        if not refs:
            continue
        refs = span.new_tensor(refs)
        mask = label==c
        value,idx = iou(span[mask,None],refs[:,1:]).max(1)
        assignment[mask] = torch.where(value>=.3,refs[idx,0].long(),-1)
        error[mask] = (span[mask]-refs[idx,1:]).abs()
        best[mask] = value
    return assignment,error,best


def geometry(data,i,j):
    x,y = data['span'][i,None],data['span'][j]
    return torch.cat(((y-x)/x.diff().clamp_min(.1),iou(x,y)[...,None],
                      data['score'][j,None],data['score'][i,None,None].expand(-1,j.size(1),1)),2)


class Ranking(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(134,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,data):
        return self.net(data['x']).flatten().tanh()

    def loss(self,data,i):
        delta = self(data)
        scores = data['score'].clamp_min(1e-7).log()+delta
        j = data['near'][i]
        gt = data['id']
        good = data['strict']
        pairs = (gt[i,None]>=0)&(gt[i,None]==gt[j])&good[i,None]&~good[j]
        # Give extra weight to high-scoring competitors with the wrong boundaries.
        weight = pairs.float()*(1+(data['score'][j]>data['score'][i,None]).float())
        return (F.softplus(scores[j]-scores[i,None])*weight).sum()/weight.sum().clamp_min(1)+.05*delta[i].square().mean()


class Endpoint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(134,64),nn.GELU())
        self.ends = nn.Linear(64,2)
        self.same = nn.Sequential(nn.Linear(64+5,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,data,i):
        h = self.encode(data['x'])
        j = data['near'][i]
        pair = torch.cat(((h[i,None]-h[j]).abs(),geometry(data,i,j)),2)
        return self.ends(h),self.same(pair).squeeze(-1)

    def loss(self,data,i):
        ends,pairs = self(data,i)
        j = data['near'][i]
        ids = data['id']
        positive = ids[i]>=0
        correct = (ids[i,None]==ids[j])&positive[:,None]
        valid = j!=i[:,None]
        same = F.binary_cross_entropy_with_logits(pairs,correct.float(),reduction='none')
        target = (data['error'][i]<=1).float()
        endpoint = F.binary_cross_entropy_with_logits(ends[i],target,reduction='none')
        return (endpoint*positive[:,None]).sum()/(2*positive.sum().clamp_min(1))+(same*valid).sum()/valid.sum().clamp_min(1)

    def fuse(self,data,i):
        ends,pairs = self(data,i)
        j = data['near'][i]
        original = data['span'][i]
        valid = (pairs.sigmoid()>=.8)&(iou(original[:,None],data['span'][j])>=.5)
        scores = ends.sigmoid()
        best,at = scores[j].masked_fill(~valid[...,None],-1).max(1)
        donor = data['span'][j].gather(1,at[:,None]).squeeze(1)
        mixed = torch.where(best>scores[i]+.05,donor,original)
        return torch.where((mixed.diff()>0)&(iou(original,mixed)[:,None]>=.5),mixed,original)


class Relation(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(134,32)
        self.query = nn.Linear(134,32)
        self.value = nn.Linear(134,32)
        self.bias = nn.Linear(5,1)
        self.head = nn.Sequential(nn.Linear(134+32,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,data,i):
        x = data['x']
        j = data['near'][i]
        logits = (self.query(x[i])[:,None]*self.key(x)[j]).sum(-1)/(32**.5)
        logits = logits+self.bias(geometry(data,i,j)).squeeze(-1)
        weight = logits.masked_fill(j==i[:,None],-1e4).softmax(1)
        context = (weight[...,None]*self.value(x)[j]).sum(1)
        return self.head(torch.cat((x[i],context),1)).flatten()

    def loss(self,data,i):
        y = .5*data['iou'][i]+.5*data['strict'][i].float()
        return F.binary_cross_entropy_with_logits(self(data,i),y)
