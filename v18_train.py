import math
import random
from collections import Counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from v15_dense import Dense
from v18_features import CACHE
import localize_v15 as v15


class Fast(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(nn.LayerNorm(1664), nn.Linear(1664,128))
        self.motion = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64))
        # Each token spans a pair of original frames.
        self.filters = nn.ModuleList(nn.Conv1d(192,128,k) for k in (2,4))

    def forward(self,x):
        z = torch.cat((self.appearance(x[:,:1664]),self.motion(x[:,1664:])),1).T[None]
        return F.gelu(torch.cat([conv(F.pad(z,(k//2-1,k//2))) for conv,k in zip(self.filters,(2,4))],1)[0].T)


class People(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.LayerNorm(1152),nn.Linear(1152,128),nn.GELU())
        self.combine = nn.Sequential(nn.Linear(128*2+9,256),nn.GELU())
        self.attention = nn.Linear(256,1)

    def forward(self,x):
        people,track = x
        appearance = self.visual(people[:,:,:1152])
        coords = people[:,:,1152:]
        state = torch.cat((appearance,coords[:,:,:4]),2)
        # A slot can be recycled, so only compare two observations of the same person.
        linked = (track[1:]==track[:-1]) & (track[1:]>0)
        change = F.pad(state.diff(dim=0)*linked[:,:,None],(0,0,0,0,1,0))
        z = self.combine(torch.cat((appearance,coords,change),2))
        valid = (track>0)[:,:,None]
        att = self.attention(z).masked_fill(~valid,-1e4).softmax(1)*valid
        return (att*z).sum(1)


def detector(kind,seed):
    torch.manual_seed(seed)
    net = Dense()
    if kind=='short':
        net.input = Fast()
    elif kind=='people':
        net.input = People()
    elif kind!='global':
        raise ValueError(kind)
    return net.cuda()


def dataset(ids,kind):
    if kind=='global':
        return {v:v15.load(v,False) for v in ids}
    result = {}
    for v in ids:
        fast,people,track,step,duration = torch.load(CACHE/f'{v}.pt',weights_only=True,mmap=True,map_location='cpu')
        result[v] = (fast if kind=='short' else (people,track),step,duration)
    return result


def take(x,indices):
    if isinstance(x,tuple):
        return x[0][indices].cuda().float(),x[1][indices].cuda()
    return x[indices].cuda().float()


def example(video,truth,weights,rng,hard):
    x,step,duration = video
    length = len(x[0]) if isinstance(x,tuple) else len(x)
    speed = rng.choice((.8,1.,1.,1.25))
    count = min(length,round(512*speed))
    start = rng.randint(0,length-count)
    if truth and (hard or rng.random()<.75):
        j = rng.choice(hard) if hard else rng.choices(range(len(truth)),weights)[0]
        a,b = truth[j][3:]
        start = int((a+b)/2/step-rng.uniform(.25,.75)*count)
        start = max(0,min(length-count,start))
    lo,hi = start*step,min((start+count)*step,duration)
    idx = torch.arange(0,count,speed).long()+start
    labels = [(c,(max(a,lo)-lo)/speed,(min(b,hi)-lo)/speed) for c,_,_,a,b in truth if a<hi and b>lo]
    return take(x,idx),step,torch.tensor(labels,device='cuda',dtype=torch.float32).reshape(-1,3)


def fit(kind,data,ids,truth,updates,seed=42,hard=None,net=None,tag=''):
    model = detector(kind,seed) if net is None else net
    model.train()
    rng = random.Random(seed)
    freq = Counter(c for v in ids for c,*_ in truth[v])
    weights = {v:[(4 if kind=='short' and b-a<2 else 1)/math.sqrt(freq[c])
                  for c,_,_,a,b in truth[v]] for v in ids}
    opt = torch.optim.AdamW(model.parameters(),lr=.0002 if net is None else .00005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,updates)
    total = torch.zeros((),device='cuda')
    order = list(ids)
    difficult = [v for v in ids if hard and hard.get(v)]
    for j in range(updates):
        if j%len(ids)==0:
            rng.shuffle(order)
        focus = bool(difficult) and j%2==1
        v = rng.choice(difficult) if focus else order[j%len(ids)]
        x,step,y = example(data[v],truth[v],weights[v],rng,hard[v] if focus else None)
        loss = model.loss(x,step,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        total += loss.detach()
        if j+1 in (len(ids),updates):
            print('fit',tag,kind,j+1,total.item()/(j+1),flush=True)
    return model.eval()


@torch.no_grad()
def proposals(model,video):
    x,step,duration = video
    # Identical proposal density per second, independent of a video's FPS.
    pool = model.propose(take(x,slice(None)),step,duration,math.ceil(duration*90))
    return v15.suppress(pool,pool['score'].numpy())


def mine(kind,data,ids,truth):
    order = ids.copy()
    random.Random(42).shuffle(order)
    misses = {}
    for fold in range(3):
        held = set(order[fold::3])
        fit_ids = [v for v in order if v not in held]
        net = fit(kind,data,fit_ids,truth,12*len(fit_ids),tag=f'OOF{fold}')
        for v in held:
            events = sorted(proposals(net,data[v]),key=lambda e:-e['score'])[:math.ceil(data[v][2]*4)]
            found = {id(t) for _,t,_ in v15.v6.match_events(events,truth[v])[3]}
            misses[v] = [j for j,t in enumerate(truth[v]) if id(t) not in found]
    assert set(misses)==set(ids)
    return misses


def nested(ids,truth,seed):
    # Greedy video-level multilabel stratification; no validation statistics.
    rng = random.Random(seed)
    order = ids.copy()
    rng.shuffle(order)
    freq = np.array([np.bincount([g[0] for g in truth[v]],minlength=65) for v in order],float)
    mean = freq.mean(0)
    selected = []
    counts = np.zeros(65)
    remaining = np.ones(len(order),bool)
    for k in range(1,len(order)+1):
        error = (((counts+freq-k*mean)**2)/(1+k*mean)).sum(1)
        error[~remaining] = np.inf
        # Randomize among the three closest profiles across seeds.
        j = rng.choice(np.argsort(error)[:min(3,len(order)-k+1)])
        remaining[j] = False
        selected.append(order[j])
        counts += freq[j]
    return selected
