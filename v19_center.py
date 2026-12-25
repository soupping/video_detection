"""Isolate short-event representation on V18's two-frame features."""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F

import localize_v15 as v15
from v18_train import detector, take


class Center(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.input = base.input
        self.block = base.blocks[0]
        self.cls = base.cls
        self.offset = nn.Linear(256,65)
        self.width = nn.Linear(256,65)

    def forward(self,x):
        z = self.input(x)
        z = z+self.block(z.T[None])[0].T
        return self.cls(z),self.offset(z).tanh()*.5,self.width(z).sigmoid()

    def loss(self,x,step,gt):
        logits,offset,width = self(x)
        target = torch.zeros_like(logits)
        reg = logits.new_zeros(())
        if len(gt):
            classes,a,b = gt.T
            c = classes.long()
            center = (a+b)/(2*step)
            i = center.long().clamp(0,len(x)-1)
            target[i,c] = 1
            reg = F.smooth_l1_loss(offset[i,c],center-i-.5,beta=.1)
            reg = reg+F.smooth_l1_loss(width[i,c],b-a,beta=.1)
        focal = F.binary_cross_entropy_with_logits(logits,target,reduction='none')*(target-logits.sigmoid()).square()
        return focal.sum()/target.sum().clamp_min(1)+reg

    @torch.no_grad()
    def propose(self,x,step,duration,limit):
        logits,offset,width = self(x)
        peaks = F.max_pool1d(logits.T[None],3,1,1)[0].T
        score,idx = logits.masked_fill(logits<peaks,-torch.inf).flatten().topk(min(limit,logits.numel()))
        i,c = idx//65,idx%65
        center = (i+.5+offset[i,c])*step
        half = width[i,c]/2
        span = torch.stack((center-half,center+half),1).clamp(0,duration)
        ok = score.isfinite() & (span[:,1]>span[:,0])
        return dict(span=span[ok].cpu(),label=c[ok].cpu(),score=score[ok].sigmoid().cpu())


def paired(data,truth,out,epochs=30):
    nets = {'H0':detector('short',42),'H1':Center(detector('short',42)).cuda()}
    opts = {k:torch.optim.AdamW(net.parameters(),lr=.0002) for k,net in nets.items()}
    schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs) for opt in opts.values()]
    rng = random.Random(42)
    order = list(data)
    for epoch in range(epochs):
        rng.shuffle(order)
        for v in order:
            x,step,duration = data[v]
            short = [(c,a,b) for c,_,_,a,b in truth[v] if b-a<1]
            start = rng.randint(0,max(0,len(x)-512))
            if short and rng.random()<.75:
                _,a,b = rng.choice(short)
                start = max(0,min(len(x)-512,int((a+b)/(2*step))-rng.randint(128,384)))
            lo,hi = start*step,min(duration,(start+512)*step)
            labels = [(c,a-lo,b-lo) for c,a,b in short if lo<=a and b<=hi]
            gt = torch.tensor(labels,device='cuda',dtype=torch.float32).reshape(-1,3)
            chunk = take(x,slice(start,start+512))
            for tag,net in nets.items():
                loss = net.loss(chunk,step,gt)
                opts[tag].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opts[tag].step()
        for schedule in schedules:
            schedule.step()
        if epoch in (0,epochs-1):
            print('center pair',epoch+1,flush=True)
    for tag,net in nets.items():
        torch.save(net.state_dict(),out/f'{tag}.pt')
        yield tag,net.eval()


@torch.no_grad()
def short_events(net,data):
    events = {}
    for v,(x,step,duration) in data.items():
        pool = net.propose(take(x,slice(None)),step,duration,math.ceil(duration*90))
        idx = pool['span'].diff().flatten()<1
        pool = {k:pool[k][idx] for k in ('label','span','score')}
        events[v] = v15.suppress(pool,pool['score'].numpy())
    return events
