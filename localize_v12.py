"""After v12_streams.py: pixi run --locked python -u localize_v12.py"""
import json
import random
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import localize_v6 as v6
from localize_v10 import _budget
from v12_detector import Detector
from v12_streams import ROOT, SPLIT


def load(v,tsm):
    x,step,duration = torch.load(ROOT/f'{v}.pt',weights_only=True,map_location='cpu')
    if tsm:
        d = torch.load(v6.MT.with_name(v6.MT.name+'_B-tsm16')/f'{v}.pt',weights_only=False,map_location='cpu')
        times = np.asarray(d['times'])
        anchors = (np.arange(len(x))+.5)*step
        j = np.searchsorted(times,anchors).clip(1,len(times)-1)
        j -= anchors-times[j-1] < times[j]-anchors
        x = d['features'][j]
    return x,step,duration


def windows(data,stride,size=256):
    for v,(x,step,duration) in data.items():
        last = max(0,len(x)-size)
        for i in [*range(0,last,stride),last]:
            yield v,i,i*step,min(duration,(i+size)*step)


def detection_map(events,store):
    ranked = defaultdict(list)
    truth = defaultdict(lambda:defaultdict(list))
    for v,items in events.items():
        for e in items:
            ranked[e['class_id']].append((e['score'],v,e['start'],e['end']))
        for c,_,_,s,b in store.intervals[v]:
            truth[c][v].append((s,b))
    aps = []
    for c,by_video in truth.items():
        count = sum(map(len,by_video.values()))
        preds = sorted(ranked[c],reverse=True)
        hits = np.zeros((9,len(preds)))
        used = defaultdict(set)
        for i,(_,v,s,b) in enumerate(preds):
            overlaps = sorted(((min(b,y)-max(s,x))/max(1e-9,max(b,y)-min(s,x)),j) for j,(x,y) in enumerate(by_video[v]))
            for k in range(9):
                for iou,j in reversed(overlaps):
                    if iou < (k+1)/10:
                        break
                    if j not in used[v,k]:
                        used[v,k].add(j)
                        hits[k,i] = 1
                        break
        precision = hits.cumsum(1)/np.arange(1,len(preds)+1)
        envelope = np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
        aps.append((envelope*hits).sum(1)/count)
    return round(float(np.mean(aps)*100),3)


@torch.no_grad()
def evaluate(model,data,store):
    model.eval()
    groups = defaultdict(list)
    for v,i,start,end in windows(data,64):
        logits,spans = model(data[v][0][i:i+256].cuda().float())[-1]
        scores,idx = logits.sigmoid().flatten().topk(min(600,logits.numel()))
        proposals = (spans[idx//65]*(end-start)+start).tolist()
        for (s,b),score,c in zip(proposals,scores.tolist(),(idx%65).tolist()):
            if b>s:
                groups[v,c].append((s,b,score))
    events = {v:[] for v in data}
    for (v,c),items in groups.items():
        arr = np.asarray(items)
        events[v].extend(v6.suppress(c,arr[:,:2],arr[:,2],1e-12,False))
    ranked = sorted((e for items in events.values() for e in items),key=lambda e:-e['score'])
    keep = {id(e) for e in ranked[:32701]}
    if len(keep)<32701:
        raise ValueError(f'候选不足: {len(keep)}')
    selected = ((v,[e for e in items if id(e) in keep]) for v,items in events.items())
    return dict(det_map=detection_map(events,store),equal_count=v6.event_metrics(selected,store,ranked[32700]['score']),
                equal_fp=_budget(events,store,30026))


def train(stage,train_data,val_data,store,out):
    torch.manual_seed(42)
    model = Detector(stage).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=2e-4)
    chunks = list(windows(train_data,192))
    with SummaryWriter(out/stage) as writer:
        for epoch in range(1,31):
            model.train()
            if epoch==28:
                opt.param_groups[0]['lr'] *= .1
            order = chunks.copy()
            random.Random(epoch+42).shuffle(order)
            total = torch.zeros((),device='cuda')
            for j,(v,i,start,end) in enumerate(order):
                gt = [(c,max(start,a),min(end,b)) for c,_,_,a,b in store.intervals[v] if a<end and b>start]
                target = torch.tensor(gt,dtype=torch.float32,device='cuda').reshape(-1,3)
                x = train_data[v][0][i:i+256].cuda().float()
                loss = model.loss(model(x),target[:,0].long(),(target[:,1:]-start)/(end-start),end-start)
                size = min(8,len(order)-(j//8)*8)
                (loss/size).backward()
                if (j+1)%8==0 or j+1==len(order):
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                total += loss.detach()
            value = total.item()/len(order)
            writer.add_scalar('loss',value,epoch)
            print(stage,epoch,'loss',value,flush=True)
            if epoch%10==0:
                torch.save(dict(model=model.state_dict(),stage=stage,epoch=epoch),out/f'{stage}.pt')
                result = evaluate(model,val_data,store)
                (out/f'{stage}-{epoch}.json').write_text(json.dumps(result,indent=2))
                print(stage,epoch,result,flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids).intersection(val)
    _,gt = v6.load_class_intervals()
    intervals = {}
    for v in ids+val:
        d = torch.load(v6.MT.with_name(v6.MT.name+'_B-tsm16')/f'{v}.pt',weights_only=False,map_location='cpu')
        intervals[v] = v6.v4.intervals_frames(np.asarray(d['times']),gt[v])
    assert sum(len(intervals[v]) for v in val)==3687
    store = SimpleNamespace(intervals=intervals)
    out = ROOT/'ablation'
    out.mkdir(exist_ok=True)
    (out/'split.json').write_text(json.dumps(dict(train=ids,val=val)))
    for stage in 'ABCDE':
        if (out/f'{stage}-30.json').exists():
            continue
        print('START',stage,len(ids),len(val),out,flush=True)
        train(stage,{v:load(v,stage=='B') for v in ids},{v:load(v,stage=='B') for v in val},store,out)


if __name__=='__main__':
    main()
