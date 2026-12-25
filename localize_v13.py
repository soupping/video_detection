"""pixi run --locked python -u localize_v13.py: two independent frozen-H ablations."""
import json
import random
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from localize_v12plus import DetectorPlus, ROOT, SPLIT, build_intervals, load, windows, v6
from localize_v12 import detection_map
from localize_v10 import _budget


@torch.no_grad()
def candidates(model, video, scale=1, *, reserve=0):
    # Last decoder query contains instance, start and end embeddings (128+64+64).
    captured = []
    hook = model.layers[-1].register_forward_hook(lambda m, args, out: captured.append(out[0]))
    features, step, duration = video
    chunks = []
    try:
        size = 256*scale
        for _, i, start, end in windows({0:video},64*scale,size):
            logits, span = model(features[i:i+size].cuda().float())[-1]
            prob = logits.sigmoid()
            limit = min(600,logits.numel())
            if reserve:
                # Reserve a few slots per class, fill the rest by global score.
                k = min(reserve,len(prob),limit//prob.size(1))
                first = prob.topk(k,dim=0).indices*prob.size(1)+torch.arange(prob.size(1),device=prob.device)
                first = first.flatten()
                rest = prob.flatten().index_fill(0,first,-1).topk(limit-len(first)).indices
                idx = torch.cat((first,rest))
                score = prob.flatten()[idx]
            else:
                score, idx = prob.flatten().topk(limit)
            bounds = span[idx//65]*(end-start)+start
            valid = bounds[:,1] > bounds[:,0]
            chunks.append(torch.cat((bounds,score[:,None],(idx%65)[:,None],captured.pop()[idx//65]),1)[valid])
    finally:
        hook.remove()
    # Precompute local sample indices on the original full-video timeline, not clipped to windows.
    records = torch.cat(chunks).cpu()
    return dict(span=records[:,:2].contiguous(), score=records[:,2].contiguous(),
                label=records[:,3].long(), query=records[:,4:].half(),
                visual=model.project(features.cuda().float()).half().cpu(), step=step, duration=duration)


def targets(cache, truth):
    span = cache['span']
    gt = torch.zeros_like(span)
    quality = torch.zeros_like(span)
    for c in cache['label'].unique().tolist():
        refs = [(s,e) for label,_,_,s,e in truth if c==label]
        if not refs:
            continue
        mask = cache['label']==c
        z = span[mask]
        refs = torch.tensor(refs,dtype=torch.float32)
        a,b = z.T[:,:,None]
        x,y = refs.T
        iou = (torch.minimum(b,y)-torch.maximum(a,x)).clamp_min(0)/(torch.maximum(b,y)-torch.minimum(a,x)).clamp_min(1e-7)
        best,j = iou.max(1)
        gt[mask] = refs[j]
        quality[mask,0] = best
        quality[mask,1] = ((best>=.3)&((z-refs[j]).abs().amax(1)<=1)).float()
    cache.update(gt=gt,quality=quality)


def sample(h, times, step):
    index = (times/step-.5).clamp(0,len(h)-1)
    lo = index.long()
    return torch.lerp(h[lo],h[(lo+1).clamp_max(len(h)-1)],(index-lo)[...,None])


class Quality(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(65,32)
        self.visual = nn.Linear(256,32)
        self.net = nn.Sequential(nn.Linear(256+32+2+5*32,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,2))
        self.register_buffer('grid',torch.linspace(0,1,5))

    def forward(self,cache,idx):
        span = cache['span'][idx].cuda()
        t = span[:,:1]+span.diff()*self.grid
        h = self.visual(cache['visual'].cuda().float())
        context = sample(h,t,cache['step']).flatten(1)
        q = cache['query'][idx].cuda().float()
        return self.net(torch.cat((q,self.label(cache['label'][idx].cuda()),cache['score'][idx,None].cuda(),
                                   span.diff().log1p(),context),1))


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(65,24)
        self.visual = nn.Linear(256,32)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(17*32+24+64+1,128),nn.LayerNorm(128),
                                               nn.GELU(),nn.Linear(128,1)) for _ in range(2))
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.register_buffer('grid',torch.linspace(-1,1,17))

    def forward(self,cache,idx):
        span = cache['span'][idx].cuda()
        width = span.diff()
        radius = (width*.5).clamp(1,6)
        h = self.visual(cache['visual'].cuda().float())
        cls = self.label(cache['label'][idx].cuda())
        bounds = cache['query'][idx,128:].cuda().float().chunk(2,1)
        shifts = []
        for k,head in enumerate(self.heads):
            t = span[:,k:k+1]+radius*self.grid
            context = sample(h,t,cache['step']).flatten(1)
            shifts.append(head(torch.cat((context,cls,bounds[k],width.log1p()),1)))
        adjusted = (span+radius*torch.cat(shifts,1).tanh()).clamp(0,cache['duration'])
        return torch.where(adjusted.diff()>0,adjusted,span)


def train_video(stage,net,cache,opt):
    y = cache['quality']
    if stage=='A':
        idx = torch.randperm(len(y))
    else:
        idx = torch.where(y[:,0]>=.3)[0]
        idx = idx[torch.randperm(len(idx))]
    total = torch.zeros((),device='cuda')
    for part in idx.split(2048):
        if not len(part):
            continue
        pred = net(cache,part)
        if stage=='A':
            loss = F.binary_cross_entropy_with_logits(pred,y[part].cuda())
        else:
            gt = cache['gt'][part].cuda()
            weight = 1+(gt.diff()>=4).float()
            err = F.smooth_l1_loss(pred,gt,reduction='none',beta=.5)
            loss = (weight*err).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        total += loss.detach()*len(part)
    return total,len(idx)


def suppress(cache,scores):
    events = []
    spans = cache['span'].numpy()
    labels = cache['label'].numpy()
    for c in np.unique(labels):
        idx = np.flatnonzero(labels==c)
        while len(idx):
            j = idx[scores[idx].argmax()]
            a,b = spans[j].tolist()
            events.append(dict(class_id=int(c),start=a,end=b,score=float(scores[j]),index=int(j)))
            x,y = spans[idx].astype(np.float64).T
            keep = (np.minimum(y,b)-np.maximum(x,a)) < .5*(np.maximum(y,b)-np.minimum(x,a))
            idx = idx[keep]
    return events


@torch.no_grad()
def predict(stage,net,cache,base):
    if stage=='A':
        logits = net(cache,torch.arange(len(cache['score'])))
        iou,strict = logits.sigmoid().unbind(1)
        scores = cache['score'].numpy()*(.5+iou+strict).cpu().numpy()
        return suppress(cache,scores)
    idx = torch.tensor([e['index'] for e in base],dtype=torch.long)
    spans = net(cache,idx).tolist()
    return [dict(e,start=s,end=b) for e,(s,b) in zip(base,spans)]


def metrics(events,store):
    ranked = sorted((e for items in events.values() for e in items),key=lambda e:-e['score'])
    def at(n):
        keep = {id(e) for e in ranked[:n]}
        return {v:[e for e in items if id(e) in keep] for v,items in events.items()}
    fixed = at(32701)
    pairs = [pair for v,items in fixed.items() for pair in v6.match_events(items,store.intervals[v])[3]]
    return dict(det_map=detection_map(events,store),equal_count=v6.event_metrics(fixed.items(),store,ranked[32700]['score']),
                equal_fp=_budget(events,store,30026),long_strict=sum(int(t[4]-t[3]>=4 and max(abs(e['start']-t[3]),abs(e['end']-t[4]))<=1) for e,t,_ in pairs))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids)&set(val)
    store = SimpleNamespace(intervals=build_intervals(ids+val))
    out = ROOT/f'v13-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out,len(ids),len(val),flush=True)
    model = DetectorPlus('H')
    model.load_state_dict(torch.load(ROOT/'plus/H-best.pt',map_location='cpu',weights_only=True)['model'])
    # Match V12 evaluation kernels: freeze via @no_grad and exclude H from both optimizers.
    model.cuda().eval()
    validation = {v:candidates(model,load(v,False)) for v in val}
    base = {v:suppress(cache,cache['score'].numpy()) for v,cache in validation.items()}
    result = metrics(base,store)
    print('H',result,flush=True)
    assert (result['equal_fp']['tp'],result['equal_fp']['strict_tp'])==(2858,1999)
    (out/'H.json').write_text(json.dumps(result,indent=2))
    training = {}
    for i,v in enumerate(ids,1):
        cache = candidates(model,load(v,False))
        targets(cache,store.intervals[v])
        training[v] = cache
        if i%40==0:
            print('cache',i,flush=True)
    del model
    for stage,cls in [('A',Quality),('B',Refine)]:
        torch.manual_seed(42)
        net = cls().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.0003)
        best = -1
        with SummaryWriter(out/stage) as writer:
            for epoch in range(1,21):
                order = ids.copy()
                random.Random(42+epoch).shuffle(order)
                total = torch.zeros((),device='cuda')
                count = 0
                net.train()
                for v in order:
                    loss,n = train_video(stage,net,training[v],opt)
                    total += loss
                    count += n
                value = total.item()/count
                print(stage,epoch,'loss',value,'samples',count,flush=True)
                writer.add_scalar('loss',value,epoch)
                if epoch%5==0:
                    net.eval()
                    events = {v:predict(stage,net,validation[v],base[v]) for v in val}
                    result = metrics(events,store)
                    print(stage,epoch,result,flush=True)
                    (out/f'{stage}-{epoch}.json').write_text(json.dumps(result,indent=2))
                    score = result['equal_count']['strict_tp']
                    checkpoint = dict(stage=stage,epoch=epoch,model=net.state_dict(),val=result)
                    torch.save(checkpoint,out/f'{stage}.pt')
                    if score>best:
                        torch.save(checkpoint,out/f'{stage}-best.pt')
                        best = score


if __name__=='__main__':
    main()
