"""Temporal feature adaptation on the shared V17 I3D prefix."""
import copy
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from localize_v17 import EPOCHS, train_features


class TemporalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,256),nn.GELU())
        self.local = nn.Conv1d(256,256,5,padding=2)
        self.up = nn.Linear(256,2048)
        self.readout = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,256),nn.GELU())
        self.action = nn.Linear(256,65)
        self.edges = nn.Linear(256,130)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.constant_(self.action.bias,-3.)
        nn.init.constant_(self.edges.bias,-4.)

    def encode(self,x):
        z = self.down(x)
        return x+self.up(z+F.gelu(self.local(z.T[None])[0].T))

    def forward(self,x):
        z = self.readout(self.encode(x))
        return self.action(z),self.edges(z)


def targets(length,step,truth):
    # Keep simultaneous classes and intervals shorter than a feature stride.
    y = torch.zeros(length,65)
    edge = torch.zeros(length,130)
    for c,_,_,a,b in truth:
        if a>=length*step or b<=0:
            continue
        lo = max(0,math.floor(a/step))
        hi = min(length,math.ceil(b/step))
        y[lo:hi,c] = 1
        for t,col in ((a,c),(b,c+65)):
            if 0<=t<=length*step:
                i = lo if col<65 else hi-1
                edge[i,col] = 1
    return y.cuda(),edge.cuda()


def focal(logits,target):
    error = F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    return (error*(logits.sigmoid()-target).square()).sum()/target.sum().clamp_min(1)


def contrast(logits,target):
    # Within this video, contrast positive frames against the highest-scoring
    # nearby frames with no instance of that same class. Other labels may be active.
    pos = target.bool()
    nearby = F.max_pool1d(target.T[None],33,1,16)[0].T.bool() & ~pos
    hard = logits.masked_fill(~nearby,-1e4).amax(0)
    valid = pos & nearby.any(0)
    return (F.softplus(hard-logits+.5)*valid).sum()/valid.sum().clamp_min(1)


class Arm:
    def __init__(self,tag,tails,head):
        self.tag = tag
        self.tails = nn.ModuleList(copy.deepcopy(tails)).eval().requires_grad_(tag!='B')
        self.head = copy.deepcopy(head)
        groups = [dict(params=self.head.parameters(),lr=2e-4)]
        if tag!='B':
            groups.append(dict(params=self.tails.parameters(),lr=1e-5))
        self.opt = torch.optim.AdamW(groups)
        self.steps = 0

    def pooled(self,mid):
        with torch.autocast('cuda',dtype=torch.float16):
            return torch.cat([m(mid[:,k].contiguous()) for k,m in enumerate(self.tails)],1).float()

    def update(self,mid,y,edge):
        action,bounds = self.head(self.pooled(mid))
        loss = focal(action,y)
        if self.tag in ('D','F'):
            loss = loss+.3*contrast(action,y)
        if self.tag in ('E','F'):
            loss = loss+.5*focal(bounds,edge)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        # Auxiliary gradients must not change the shared clipping scale of other groups.
        for group in self.opt.param_groups:
            nn.utils.clip_grad_norm_(group['params'],1,error_if_nonfinite=True)
        self.opt.step()
        self.steps += 1
        return loss.detach()

    def save(self,out,epoch):
        tmp = out/f'{self.tag}.tmp'
        torch.save(dict(tag=self.tag,epoch=epoch,steps=self.steps,head=self.head.state_dict(),
                        tails=self.tails.state_dict()),tmp)
        tmp.replace(out/f'{self.tag}.pt')


def train_epoch(arms,source,truth,epoch):
    losses = torch.zeros(len(arms),device='cuda')
    count = 0
    for j,(v,mid,step,_) in enumerate(source,1):
        y,edge = targets(len(mid),step,truth[v])
        starts = list(range(0,len(mid),256))
        random.Random(f'{epoch}:{v}').shuffle(starts)
        for start in starts:
            ix = slice(start,start+256)
            x = mid[ix].cuda()
            for k,arm in enumerate(arms):
                losses[k] += arm.update(x,y[ix],edge[ix])
            count += 1
        if j==1 or j%40==0:
            print('adapt',epoch,j,'videos',count,'steps', (losses/count).tolist(),flush=True)
    return (losses/count).tolist()


def train(ids,truth,prefixes,tails,work,out):
    torch.manual_seed(42)
    head = TemporalHead().cuda()
    arms = [Arm(tag,tails,head) for tag in 'BCDEF']
    cache = work/'prefix'
    cache.mkdir()
    for epoch in range(1,EPOCHS+1):
        order = ids.copy()
        random.Random(42+epoch).shuffle(order)
        source = train_features(order,prefixes,work,cache,epoch)
        losses = train_epoch(arms,source,truth,epoch)
        assert len({arm.steps for arm in arms})==1
        for arm in arms:
            arm.save(out,epoch)
        print('epoch',epoch,arms[0].steps,losses,flush=True)
    return arms
