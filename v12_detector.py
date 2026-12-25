"""DualDETR-style one-dimensional implementation, one feature window per forward."""
import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def endpoints(center, width):
    return torch.stack((center-width/2,center+width/2),-1).clamp(0,1)


class Block(nn.Module):
    def __init__(self,d,decoder=True):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d,4) if decoder else None
        self.pos = nn.Linear(2,d)
        self.offset = nn.Linear(d,32)
        self.weight = nn.Linear(d,32)
        self.value = nn.Linear(d,d)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Dropout(.1),nn.Linear(2*d,d))
        self.out = nn.LayerNorm(d)

    def forward(self,q,memory,center,scale):
        z = q+self.pos(torch.stack((center,scale),-1))
        if self.self_attn is not None:
            q = q+self.self_attn(z,z,q,need_weights=False)[0]
        # Four heads each sample eight continuous, query-dependent time positions.
        points = center[:,None]+scale[:,None]*self.offset(z)
        grid = torch.stack((points*2-1,torch.zeros_like(points)),-1).view(len(q),4,8,2).transpose(0,1)
        values = self.value(memory).T.reshape(4,-1,1,len(memory))
        sampled = F.grid_sample(values,grid,align_corners=False,padding_mode='border')
        weights = self.weight(z).view(len(q),4,8).softmax(-1)
        context = (sampled.permute(2,0,1,3)*weights[:,:,None]).sum(-1).flatten(1)
        h = self.norm(q+context)
        return self.out(h+self.ff(h))


class Layer(nn.Module):
    def __init__(self,boundary):
        super().__init__()
        self.instance = Block(128)
        self.cls = nn.Linear(128,65)
        self.reg = nn.Linear(128,2)
        self.boundary = Block(64) if boundary else None
        if boundary:
            self.shift = nn.Linear(64,1)

    def forward(self,q,h,span):
        width = span.diff().squeeze(-1).clamp_min(1/len(h))
        center = span.mean(-1)
        inst = self.instance(q[:,:128],h[:,:128],center,width)
        dc,dw = self.reg(inst).unbind(-1)
        pred = endpoints(center+dc.tanh()*width*.5,width*dw.clamp(-2,2).exp())
        parts = [inst]
        if self.boundary is not None:
            for i,start in enumerate((128,192)):
                parts.append(self.boundary(q[:,start:start+64],h[:,start:start+64],span[:,i],width))
            delta = self.shift(torch.stack(parts[1:],1)).squeeze(-1).tanh()
            edges = (span+width[:,None]*delta*.45).clamp(0,1)
            pred = (pred+edges)/2
        return torch.cat(parts,1),self.cls(inst),pred


class Detector(nn.Module):
    def __init__(self,stage):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,256))
        self.encoder = nn.ModuleList(Block(256,False) for _ in range(3))
        self.proposal = nn.Linear(256,67)
        self.layers = nn.ModuleList(Layer(stage!='C') for _ in range(4))
        if stage=='D':
            self.content = nn.Embedding(150,256)
            self.positions = nn.Parameter(torch.logit((torch.arange(150)+.5)/150))
            self.width = nn.Parameter(torch.full((150,),-2.5))
        self.extra = stage=='E'
        for head in [self.proposal]+[layer.cls for layer in self.layers]:
            nn.init.constant_(head.bias[:65],-4.6)

    def forward(self,x):
        h = self.project(x)
        anchors = (torch.arange(len(x),device=x.device)+.5)/len(x)
        for layer in self.encoder:
            h = layer(h,h,anchors,torch.full_like(anchors,8/len(x)))
        scores,dist = self.proposal(h).split([65,2],-1)
        spans = (anchors[:,None]+F.softplus(dist)*x.new_tensor([-8,8])/len(x)).clamp(0,1)
        results = [(scores,spans)]
        n = min(150,len(x))
        if hasattr(self,'content'):
            idx = torch.linspace(0,149,n,device=x.device).round().long()
            q = self.content(idx)
            span = endpoints(self.positions[idx].sigmoid(),self.width[idx].sigmoid())
        else:
            idx = scores.amax(1).topk(n).indices
            q,span = h[idx],spans[idx].detach()
        for layer in self.layers:
            q,cls,span = layer(q,h,span)
            results.append((cls,span))
            span = span.detach()
        return results

    def loss(self,outputs,labels,truth,seconds):
        total = 0
        for logits,spans in outputs:
            p = logits.sigmoid()
            pos = .25*(1-p).square()*F.softplus(-logits)
            neg = .75*p.square()*F.softplus(logits)
            term = 6*neg.sum()
            if len(labels):
                a,b = spans.T[:,:,None]
                c,d = truth.T
                iou = (torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0)/(torch.maximum(b,d)-torch.minimum(a,c)).clamp_min(1e-7)
                cost = 6*(pos-neg)[:,labels]+5*torch.cdist(spans,truth,p=1)+2*(1-iou)
                r,t = linear_sum_assignment(cost.detach().cpu().numpy())
                term = term+cost[r,t].sum()
                if self.extra:
                    errors = (spans[r]-truth[t]).abs().amax(1)*seconds
                    term = term+F.smooth_l1_loss((errors-1).relu(),torch.zeros_like(errors),reduction='sum')
            total = total+term/max(1,len(labels))
        return total/len(outputs)
