import random
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from v19_pools import KINDS


def tables(events):
    rows = defaultdict(list)
    for branch,kind in enumerate(KINDS):
        ranked = sorted(((v,e) for v,items in events[kind].items() for e in items),key=lambda item:-item[1]['score'])
        for rank,(v,e) in enumerate(ranked,1):
            rows[v].append((e['class_id'],e['start'],e['end'],branch,e['score'],rank/len(ranked),
                            (1 if branch==0 else .25)/rank))
    return {v:np.asarray(items) for v,items in rows.items()}


def overlap(a,b,x,y):
    return (np.minimum(b,y)-np.maximum(a,x)).clip(0)/np.maximum(np.maximum(b,y)-np.minimum(a,x),1e-8)


def features(rows,truth=None):
    c,a,b,k,score,rank,_ = rows.T
    cls = c.astype(int)
    length = b-a
    support = np.zeros((len(c),3))
    labels = np.zeros((len(c),3),np.float32)
    edges = []
    for label in np.unique(cls):
        ix = np.flatnonzero(cls==label)
        x,y = a[ix,None],b[ix,None]
        for branch in range(3):
            j = ix[k[ix]==branch]
            if len(j):
                support[ix,branch] = (overlap(x,y,a[j],b[j])*(-np.log(rank[j]))).max(1)
        if truth is None:
            continue
        ids = np.array([j for j,t in enumerate(truth) if t[0]==label],int)
        if not len(ids):
            continue
        l,r = np.array([truth[j][3:] for j in ids]).T
        iou = overlap(x,y,l,r)
        ok = iou>=.3
        strict = ok & (np.maximum(abs(x-l),abs(y-r))<=1)
        labels[ix,0] = ok.any(1)
        labels[ix,2] = strict.any(1)
        # Maximize cardinality first, then prefer better overlap among equal matchings.
        p,g = linear_sum_assignment(ok*(1+len(ids)+iou),maximize=True)
        labels[ix[p[ok[p,g]]],1] = 1
        i,j = np.where(ok)
        edges.append(np.stack((ix[i],ids[j])))
    f = np.column_stack((np.log(length.clip(.01)),np.log(score.clip(1e-8)),np.log(rank),
                         np.eye(3)[k.astype(int)],support))
    inputs = (torch.as_tensor(f,dtype=torch.float32,device='cuda'),torch.as_tensor(cls,device='cuda'))
    if truth is None:
        return inputs
    links = np.concatenate(edges,1) if edges else np.empty((2,0),int)
    return (*inputs,torch.from_numpy(labels).cuda(),torch.from_numpy(links).cuda(),len(truth))


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls = nn.Embedding(65,8)
        self.score = nn.Sequential(nn.Linear(17,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x,c):
        return self.score(torch.cat((x,self.cls(c)),1)).flatten()


def coverage_loss(logits,edges,ntruth,budget):
    # Smooth top-k with implicit threshold gradient. Duplicate hits saturate at one per GT.
    i,j = edges
    if not len(i):
        return logits.new_zeros(())
    with torch.no_grad():
        low,high = logits.min()-12,logits.max()+12
        for _ in range(18):
            mid = (low+high)/2
            more = ((logits-mid)/.35).sigmoid().sum()>budget
            low,high = torch.where(more,mid,low),torch.where(more,high,mid)
        p = ((logits-mid)/.35).sigmoid()
        w = p*(1-p)
    threshold = mid+((logits-logits.detach())*w).sum()/w.sum().clamp_min(1e-6)
    log_miss = F.logsigmoid((threshold-logits[i])/.35)
    return logits.new_zeros(ntruth).scatter_add_(0,j,log_miss).exp().mean()


def train_selector(stage,samples,fraction,out,epochs=15):
    torch.manual_seed(42)
    net = Selector().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    order = sorted(samples)
    column = {'C':0,'D':1,'E':0,'F':2,'G0':1}[stage]
    for epoch in range(epochs):
        random.Random(42+epoch).shuffle(order)
        total = torch.zeros((),device='cuda')
        for start in range(0,len(order),4):
            batch = [samples[v] for v in order[start:start+4]]
            x,c,y = (torch.cat([row[j] for row in batch]) for j in range(3))
            logits = net(x,c)
            loss = F.binary_cross_entropy_with_logits(logits,y[:,column])
            if stage in ('E','G0'):
                links = []
                offset = count = 0
                for xx,_,_,edges,n in batch:
                    links.append(edges+edges.new_tensor([[offset],[count]]))
                    offset += len(xx)
                    count += n
                loss = loss+.2*coverage_loss(logits,torch.cat(links,1),count,round(fraction*offset))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        if epoch in (0,epochs-1):
            print('selector',stage,epoch+1,total.item()/((len(order)+3)//4),flush=True)
    torch.save(net.state_dict(),out/f'{stage}.pt')
    return net.eval()


@torch.no_grad()
def scores(net,inputs):
    return {v:net(*x).sigmoid().cpu().numpy() for v,x in inputs.items()}


def decode(tables,ranking=None,boundary=None):
    # Geometry selection is separate from output ordering. Keep the cluster's best
    # ranking score when a more precise boundary replaces its representative.
    result = {}
    for v,rows in tables.items():
        c,a,b,_,_,_,prior = rows.T
        rank = prior if ranking is None else ranking[v]
        priority = rank if boundary is None else rank*(.25+boundary[v])
        events = []
        for label in np.unique(c):
            idx = np.flatnonzero(c==label)
            while len(idx):
                i = idx[priority[idx].argmax()]
                group = overlap(a[i],b[i],a[idx],b[idx])>=.5
                events.append(dict(class_id=int(label),start=float(a[i]),end=float(b[i]),
                                   score=float(rank[idx[group]].max())))
                idx = idx[~group]
        result[v] = events
    return result
