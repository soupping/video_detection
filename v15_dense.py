"""Class-specific distances in feature steps, with soft targets between adjacent bins."""
import torch
from torch import nn
import torch.nn.functional as F

BINS = 17
SCALES = (1, 2, 4, 8, 16)


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,256),nn.GELU())
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(256,256,5,padding=2),nn.GroupNorm(16,256),nn.GELU(),
            nn.Conv1d(256,256,3,padding=1),nn.GroupNorm(16,256),nn.GELU()) for _ in SCALES)
        self.cls = nn.Linear(256,65)
        self.dist = nn.Linear(256,65*2*BINS)
        nn.init.constant_(self.cls.bias,-4.6)
        self.register_buffer('bins',torch.arange(BINS,dtype=torch.float32))

    def forward(self,x,step):
        h = self.input(x).T[None]
        levels = []
        for scale,block in zip(SCALES,self.blocks):
            if scale>1:
                h = F.avg_pool1d(h,2,ceil_mode=True)
            h = h+block(h)
            unit = step*scale
            t = (torch.arange(h.size(-1),device=h.device)+.5)*unit
            levels.append((h[0].T,t,torch.full_like(t,unit)))
        z,t,units = [torch.cat(parts) for parts in zip(*levels)]
        return z,t,units,self.cls(z)

    def distances(self,z,i,c):
        # Only regress the selected class at each positive or proposed location.
        unique,inv = i.unique(return_inverse=True)
        logits = self.dist(z[unique]).view(-1,65,2,BINS)[inv,c]
        return logits,(logits.softmax(-1)*self.bins).sum(-1)

    def loss(self,x,step,truth):
        z,t,u,scores = self(x,step)
        target = torch.zeros_like(scores)
        reg = scores.new_zeros(())
        if len(truth):
            classes,a,b = truth.T
            duration = b-a
            # Each action supervises multiple points near its center, including the
            # nearest grid point for actions shorter than a feature step.
            width = duration[None]/u[:,None]
            delta = (t[:,None]-(a+b)/2).abs()/u[:,None]
            valid = ((width>=3)|(u[:,None]==step)) & ((width<=16)|(u[:,None]==step*SCALES[-1]))
            valid &= delta <= (width*.5).clamp(.51,2.5)
            i,j = torch.where(valid)
            if len(i):
                c = classes[j].long()
                target[i,c] = 1
                offsets = torch.stack((t[i]-a[j],b[j]-t[i]),1)/u[i,None]
                offsets = offsets.clamp(0,BINS-1)
                logits,pred = self.distances(z,i,c)
                lo = offsets.long()
                hi = (lo+1).clamp_max(BINS-1)
                logp = logits.log_softmax(-1)
                nll = -torch.lerp(logp.gather(-1,lo[...,None]),logp.gather(-1,hi[...,None]),(offsets-lo)[...,None])
                intersection = torch.minimum(pred,offsets).sum(1)
                union = torch.maximum(pred,offsets).sum(1)
                reg = nll.mean()+2*(1-intersection/union.clamp_min(1e-6)).mean()
        p = scores.sigmoid()
        focal = F.binary_cross_entropy_with_logits(scores,target,reduction='none')*(target-p).square()
        return focal.sum()/target.sum().clamp_min(1)+reg

    @torch.no_grad()
    def propose(self,x,step,duration,limit):
        z,t,u,scores = self(x,step)
        score,idx = scores.sigmoid().flatten().topk(min(limit,scores.numel()))
        i,c = idx//65,idx%65
        _,dist = self.distances(z,i,c)
        spans = (t[i,None]+dist*u[i,None]*t.new_tensor([-1,1])).clamp(0,duration)
        keep = spans.diff().flatten()>0
        return dict(span=spans[keep].cpu(),score=score[keep].cpu(),label=c[keep].cpu(),
                    query=F.layer_norm(z[i[keep]],(256,)).half().cpu())
