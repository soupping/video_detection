import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from localize_v12plus import load


def intervals(ids,gt,cache=None):
    rows,labels,near,valid = [],[],[],[]
    offsets = np.array([-.5,.5,-1,1,-2,2,-4,4])
    for v in ids:
        x,step,duration = cache[v] if cache is not None else load(v,False)
        classes,a,b = np.array([(c,a,b) for c,_,_,a,b in gt[v]]).T
        length = b-a
        mid = (a+b)/2
        # Same length, nearby time, no overlap with any instance of the target class.
        alt = mid[:,None]+np.sign(offsets)*(length[:,None]+abs(offsets))
        left,right = alt-length[:,None]/2,alt+length[:,None]/2
        same = classes[:,None]==classes
        allowed = (left>=0)&(right<=duration)&~((left[:,:,None]<b)&(right[:,:,None]>a)&same[:,None,:]).any(2)
        valid.extend(allowed.any(1))
        shift = alt[np.arange(len(mid)),allowed.argmax(1)]-mid
        # Align to token centers with linear interpolation; preserve the order of four bins.
        def pool(start):
            t = (start[:,None]+length[:,None]*(np.arange(8)+.5)/8)/step-.5
            t = torch.from_numpy(t.clip(0,len(x)-1)).float()
            i = t.long()
            z = torch.lerp(x[i].float(),x[(i+1).clamp_max(len(x)-1)].float(),(t-i)[:,:,None])
            return z.view(len(a),4,2,-1).mean(2).flatten(1).half()
        rows.append(pool(a))
        near.append(pool(a+shift))
        y = np.zeros((len(mid),65),np.float32)
        i,j = np.where(np.minimum(b[:,None],b)-np.maximum(a[:,None],a)>=.3*(np.maximum(b[:,None],b)-np.minimum(a[:,None],a)))
        y[i,classes[j].astype(int)] = 1
        labels.append(torch.from_numpy(y))
    return torch.cat(rows).cuda(),torch.cat(labels).cuda(),torch.cat(near).cuda(),np.array(valid)


def probe(split,truth,cache,out,*,train_cache=None):
    x,y,_,_ = intervals(split['train'],truth,train_cache)
    z,labels,near,valid = intervals(split['val'],truth,cache)
    c = torch.tensor([t[0] for v in split['val'] for t in truth[v]],device='cuda')
    predictions,controls = [],[]
    for seed in (42,43,44):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.LayerNorm(x.size(1)),nn.Dropout(.4),nn.Linear(x.size(1),256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,65)).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.0005)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
        for epoch in range(20):
            for idx in torch.randperm(len(x),device='cuda').split(256):
                logits = model(x[idx].float())
                loss = (F.binary_cross_entropy_with_logits(logits,y[idx],reduction='none')*(y[idx]-logits.sigmoid()).square()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            pred,neg = model(z.float()),model(near.float())
            predictions.append(pred)
            controls.append(neg)
            print('probe',seed,[(pred.topk(k).indices==c[:,None]).any(1).float().mean().item() for k in (1,3,5)],flush=True)
    scores = torch.stack(predictions)
    true = scores.gather(2,c[None,:,None].expand(len(predictions),-1,1))
    ranks = (scores>true).sum(2)+1
    delta = (true-torch.stack(controls).gather(2,c[None,:,None].expand(len(predictions),-1,1))).squeeze(2)
    ap = []
    for pred in predictions:
        target = labels.gather(0,pred.argsort(dim=0,descending=True))
        positives = target.sum(0)
        precision = target.cumsum(0)/torch.arange(1,len(z)+1,device='cuda')[:,None]
        ap.append(float(((target*precision).sum(0)/positives)[positives>0].mean()))
    print('multi-label AP',ap,'paired',sum(valid),flush=True)
    np.savez(out/'B.npz',scores=scores.cpu().numpy(),ranks=ranks.cpu().numpy(),delta=delta.cpu().numpy(),valid=valid,ap=ap)
    return ranks.cpu().numpy(),delta.cpu().numpy(),valid
