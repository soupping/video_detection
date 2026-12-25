"""pixi run --locked python -u localize_v11.py：MultiTHUMOS 语义、关系注意力、边界概率与组合消融。"""
import json,random
from argparse import Namespace
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import localize_v3 as v3
import localize_v4 as v4
import localize_v6 as v6
import localize_v7 as v7
from localize_real import VIDEOS

BASE=Path('runs/localization/v9-20261223-140327/B-tsm16')
FRAMES=Path('runs/v11/frames'); CLIPS=Path('runs/v11/clips')
EPOCHS=10; THRESHOLDS=(.3,.45,.6,.75)

def labels_for(times,intervals):
    y=np.zeros((len(times),65),np.float32)
    for cid,start,end in intervals:
        idx=np.flatnonzero((times>=start)&(times<end))
        if len(idx): y[idx,cid]=1
    return torch.from_numpy(y)

def bound_targets(times,intervals):
    bs=np.zeros((len(times),65),np.float32); be=np.zeros((len(times),65),np.float32)
    for cid,start,end in intervals:
        idx=np.flatnonzero((times>=start)&(times<end))
        if len(idx):
            bs[idx[0],cid]=1; be[idx[-1],cid]=1
    return torch.from_numpy(bs),torch.from_numpy(be)

class Encoder(nn.Module):
    def __init__(self,dim=256):
        super().__init__()
        self.proj=nn.Linear(2048,dim)
        self.conv=nn.Sequential(nn.Conv1d(dim,dim,5,padding=2),nn.GELU(),nn.Conv1d(dim,dim,5,padding=4,dilation=2))
        self.norm=nn.LayerNorm(dim)
    def forward(self,x):
        h=self.proj(x).transpose(1,2)
        return self.norm((h+self.conv(h)).transpose(1,2))

class Heads(nn.Module):
    def __init__(self,bounds):
        super().__init__()
        self.cls=nn.Linear(256,65)
        self.start=nn.Linear(256,65) if bounds else None
        self.end=nn.Linear(256,65) if bounds else None
    def forward(self,h):
        out=self.cls(h)
        if self.start is None: return out,None,None
        return out,self.start(h),self.end(h)

class Semantics(nn.Module):
    def __init__(self,bounds=False,relational=False):
        super().__init__()
        self.bounds=bounds; self.relational=relational
        self.encoder=Encoder()
        self.temporal=nn.Sequential(nn.Conv1d(256,256,5,padding=2),nn.GELU(),nn.Conv1d(256,256,5,padding=2))
        self.heads=Heads(bounds)
        if relational:
            self.attn=nn.MultiheadAttention(256,4,batch_first=True)
            self.gate=nn.Linear(256,1)
    def forward(self,x):
        h=self.encoder(x)  # [B,T,256]
        h=h+self.temporal(h.transpose(1,2)).transpose(1,2)
        if self.relational:
            a=self.attn(h,h,h)[0]
            g=torch.sigmoid(self.gate(h))
            h=h+g*a
        return self.heads(h)

def frame_probs(model,x):
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        cls,s,e=model(x)
    if s is None: return cls[0].float().sigmoid().cpu().numpy(),None,None
    return cls[0].float().sigmoid().cpu().numpy(), s[0].float().sigmoid().cpu().numpy(), e[0].float().sigmoid().cpu().numpy()

@torch.inference_mode()
def eval_semantics(model,val,store,names,out,writer,tag,epoch):
    model.eval(); rows=[]
    for thr in THRESHOLDS:
        events={}
        for v in val:
            times=store.times[v]
            prob,sp,ep=frame_probs(model,store[v][0].cuda().float()[None])
            items=[]
            if sp is None:
                for c in range(65):
                    idx=np.flatnonzero(prob[:,c]>=thr)
                    if not len(idx): continue
                    # group consecutive frames into intervals
                    groups=np.split(idx,np.where(np.diff(idx)>1)[0]+1)
                    for g in groups:
                        items.append(dict(class_id=c,start=float(times[g[0]]),end=float(times[g[-1]]),score=float(prob[g,c].max())))
            else:
                for c in range(65):
                    starts=np.flatnonzero(sp[:,c]>=thr); ends=np.flatnonzero(ep[:,c]>=thr)
                    for i in range(min(len(starts),len(ends))):
                        items.append(dict(class_id=c,start=float(times[starts[i]]),end=float(times[min(ends[i],len(ends)-1)]),score=float(max(prob[:,c][starts[i]],sp[:,c][starts[i]]))))
            events[v]=items
        sel=((v,items) for v,items in events.items())
        rows.append(v6.event_metrics(sel,store,thr))
    return v6.log_rows(tag,rows,out,writer,epoch)

def main():
    torch.set_num_threads(2)
    split=json.loads((BASE.parent/'split.json').read_text())
    ids,val=split['train'],split['val']
    names,gt=v3.load_class_intervals()
    store=v6.Store(names,gt,ids+val,FRAMES)
    ck=torch.load(BASE/'B.pt',weights_only=True); alpha=ck['alpha']
    args=Namespace(**json.loads((v6.BASE/'results.json').read_text())['config'])
    out=BASE.parent.parent/'v11'; out.mkdir(exist_ok=True)
    print(out,'train',len(ids),'val',len(val),flush=True)
    with SummaryWriter(out) as writer:
        pos=sum(store[v][1].sum(0) for v in ids); n=sum(len(store[v][1]) for v in ids)
        pw=torch.tensor(np.clip((n-pos)/np.maximum(pos,1),1,20),device='cuda',dtype=torch.float32)
        def train_stage(tag,bounds=False,relational=False):
            m=Semantics(bounds=bounds,relational=relational).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=3e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
            for ep in range(1,EPOCHS+1):
                m.train(); order=ids.copy(); random.Random(42+ep).shuffle(order); total=torch.zeros((),device='cuda'); steps=0
                for v in order:
                    times=store.times[v]; y=labels_for(times,gt[v]).cuda()
                    if bounds: bs,be=bound_targets(times,gt[v]); bs,be=bs.cuda(),be.cuda()
                    size=min(args.chunk,len(times)); starts=list(range(0,max(1,len(times)-size+1),args.chunk//2)) or [0]
                    for i in range(0,len(starts),args.batch):
                        chunk=starts[i:i+args.batch]
                    xb=torch.stack([store[v][0][s:s+size] for s in chunk]).cuda().float()
                    yb=torch.stack([y[s:s+size] for s in chunk])
                    if bounds:
                        bs=torch.stack([bs[s:s+size] for s in chunk])
                        be=torch.stack([be[s:s+size] for s in chunk])
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        cls,ps,pe=m(xb)
                        loss=F.binary_cross_entropy_with_logits(cls,yb,pos_weight=pw)
                        if bounds: loss=loss+F.binary_cross_entropy_with_logits(ps,bs)+F.binary_cross_entropy_with_logits(pe,be)
                        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),5); opt.step(); total+=loss.detach(); steps+=1
                sched.step(); value=total.item()/steps; writer.add_scalar(f'{tag}/loss',value,ep); print(f'{tag} {ep}/{EPOCHS} loss {value:.4f}',flush=True)
                if ep%3==0:
                    eval_semantics(m,val,store,names,out,writer,tag,ep)
                    torch.save(dict(model=m.state_dict(),epoch=ep),out/f'{tag}.pt')
        train_stage('A')
        train_stage('B',relational=True)
        train_stage('C',bounds=True)
        train_stage('D',bounds=True,relational=True)

if __name__=='__main__': main()
