"""Query experiments use the same V12-H encoder, decoder and matching loss."""
from dataclasses import dataclass

import torch
from torch import nn

from localize_v13 import sample
from v12_improved import DetectorPlus


@dataclass(frozen=True)
class Config:
    total: int = 200
    dynamic: int = 0
    position: bool = False
    content: bool = False
    aligned: bool = False
    exchange: bool = False


STAGES = {
    'A': Config(214),
    'B': Config(214),
    'B200': Config(),
    'C': Config(dynamic=150,position=True),
    'D': Config(dynamic=150,content=True),
    'CD': Config(dynamic=150,position=True,content=True),
    'E': Config(dynamic=150,position=True,content=True,aligned=True),
    **{tag:Config(dynamic=n,position=True,content=True,aligned=True,exchange=True)
       for tag,n in [('F',150),('F100',100),('F200',200)]},
}


class Dynamic(DetectorPlus):
    def __init__(self,config):
        super().__init__('H')
        self.config = config
        if config.exchange:
            # Each row is one aligned instance/start/end triplet. Cross-channel
            # mixing lets classification see both boundaries before each update.
            self.exchange = nn.ModuleList(nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256))
                                          for _ in self.layers)
            for block in self.exchange:
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)

    def _initialize(self,h,scores,spans):
        free,prior = super()._initialize(h,scores,spans)
        cfg = self.config
        n = min(len(free),cfg.total)
        if n<len(free):
            idx = torch.linspace(0,len(free)-1,n,device=h.device).round().long()
            free,prior = free[idx],prior[idx]
        # Keep exploration slots spread over the entire window, also on short clips.
        k = round(n*cfg.dynamic/cfg.total)
        if not k:
            return free,prior
        slots = ((torch.arange(k,device=h.device)+.5)*n/k).long()
        # Allow concurrent labels to use the same time, but cap each time at two.
        best,labels = scores.detach().topk(2,dim=1)
        chosen = best.flatten().topk(k).indices.sort().values
        t = chosen//2
        c = labels.flatten()[chosen]
        proposal = spans[t].detach()
        if cfg.position:
            prior = prior.index_copy(0,slots,proposal)
        if cfg.content:
            visual = h[t]
            if cfg.aligned:
                start,end = proposal.unbind(1)
                visual = torch.cat((visual[:,:128],sample(h[:,128:192],start,1/len(h)),
                                    sample(h[:,192:],end,1/len(h))),dim=1)
            free = free.index_copy(0,slots,visual+self.class_embed(c))
        return free,prior
