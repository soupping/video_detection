"""pixi run --locked python -u localize_v15.py. Train/validation only."""
import json
import random
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from evaluate_v13_cd import RUN, selective
from localize_v13 import (ROOT, SPLIT, DetectorPlus, Quality, Refine, build_intervals,
                          candidates, load, metrics, predict, suppress, targets, train_video, v6)
from localize_v14 import Gate, choose, supervision
from v15_dense import Dense


@torch.no_grad()
def query_pool(detector, quality, video, reserve=0):
    pool = candidates(detector, video, reserve=reserve)
    idx = torch.arange(len(pool['score']))
    iou, strict = quality(pool,idx).sigmoid().unbind(1)
    pool['rank'] = pool['score']*(.5+iou+strict).cpu()
    return pool


@torch.no_grad()
def dense_pool(model, video, query):
    x,step,duration = video
    pool = model.propose(x.cuda().float(),step,duration,len(query['score']))
    pool.update(visual=query['visual'],duration=duration,step=step,rank=pool['score'])
    return pool


def merge(q,d):
    return dict(visual=q['visual'],step=q['step'],duration=q['duration'],
                **{k:torch.cat((q[k],d[k])) for k in ('span','score','label','query','rank')})


def fit_dense(data,store,out):
    torch.manual_seed(42)
    model = Dense().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    truth = {v:torch.tensor([(c,a,b) for c,_,_,a,b in store.intervals[v]],device='cuda',dtype=torch.float32).reshape(-1,3) for v in data}
    for epoch in range(1,31):
        order = list(data)
        random.Random(42+epoch).shuffle(order)
        total = torch.zeros((),device='cuda')
        for v in order:
            x,step,_ = data[v]
            loss = model.loss(x.cuda().float(),step,truth[v])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        schedule.step()
        print('dense',epoch,total.item()/len(data),flush=True)
        if epoch%10==0:
            torch.save(model.state_dict(),out/'dense.pt')
    return model.eval()


def fit_heads(models, data, store, out):
    # Dense embeddings are not H decoder embeddings. Fit a separate local refiner
    # for C, then keep it fixed in D/E/F. E alone learns shared quality scores.
    detector, quality, _, dense = models
    torch.manual_seed(42)
    refiner = Refine().cuda()
    ranker = Quality().cuda()
    opt_r = torch.optim.AdamW(refiner.parameters(),lr=.0003)
    opt_q = torch.optim.AdamW(ranker.parameters(),lr=.0003)
    samples = {}
    for v,video in data.items():
        q = query_pool(detector,quality,video)
        d = dense_pool(dense,video,q)
        joined = merge(q,d)
        targets(joined,store.intervals[v])
        samples[v] = joined,len(q['score'])
    print('heads training',len(samples),flush=True)
    for epoch in range(1,21):
        order = list(data)
        random.Random(epoch+42).shuffle(order)
        for v in order:
            pool,n = samples[v]
            if epoch<=10:
                d = {k:(t[n:] if k in ('span','score','label','gt','quality','query') else t) for k,t in pool.items()}
                train_video('B',refiner,d,opt_r)
            train_video('A',ranker,pool,opt_q)
        if epoch%5==0:
            print('heads',epoch,flush=True)
            torch.save(refiner.state_dict(),out/'dense-refine.pt')
            torch.save(ranker.state_dict(),out/'joint-quality.pt')
    return refiner.eval(),ranker.eval()


@torch.no_grad()
def decode(pool,refiners,split,ranker=None,gate=None,truth=None):
    if ranker is None:
        ranked = suppress(pool,pool['rank'].numpy())
    else:
        ranked = predict('A',ranker,pool,None)
    idx = torch.tensor([e['index'] for e in ranked],dtype=torch.long)
    old = pool['span'][idx]
    new = old.clone()
    for mask,net in zip((idx<split,idx>=split),refiners):
        if mask.any():
            new[mask] = net(pool,idx[mask]).cpu()
    if gate is None and truth is None:
        adjusted = [dict(e,start=s,end=b) for e,(s,b) in zip(ranked,new.tolist())]
        return selective(ranked,adjusted)
    x = torch.cat((pool['query'][idx].float(),old.diff().log1p(),new.diff().log1p(),new-old,
                   pool['score'][idx,None],torch.tensor([[e['score']] for e in ranked])),1)
    labels = pool['label'][idx]
    if truth is not None:
        mask,gain = supervision(old,new,labels,truth)
        return x[mask],labels[mask],gain[mask]
    spans = choose(old,new,gate(x.cuda(),labels.cuda()).cpu()>0)
    return [dict(e,start=s,end=b) for e,(s,b) in zip(ranked,spans.tolist())]


def pool_for(stage,models,video):
    detector,quality,_,dense,_,ranker = models
    q = query_pool(detector,quality,video,4 if stage=='B' else 0)
    n = len(q['score'])
    if stage in 'AB':
        return q,n,None
    d = dense_pool(dense,video,q)
    if stage=='C':
        return d,0,None
    return merge(q,d),n,ranker if stage=='E' else None


def fit_gate(stage,models,data,store,out):
    samples = []
    for v,video in data.items():
        pool,n,ranker = pool_for(stage,models,video)
        samples.append(decode(pool,(models[2],models[4]),n,ranker,truth=store.intervals[v]))
    x,labels,gain = (torch.cat(t).cuda() for t in zip(*samples))
    torch.manual_seed(42)
    gate = Gate().cuda()
    opt = torch.optim.AdamW(gate.parameters(),lr=.0005)
    for _ in range(20):
        for idx in torch.randperm(len(x),device='cuda').split(1024):
            logits = gate(x[idx],labels[idx])
            loss = F.binary_cross_entropy_with_logits(logits,(gain[idx]>0).float(),weight=gain[idx].abs())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(),1,error_if_nonfinite=True)
            opt.step()
    torch.save(gate.state_dict(),out/'gate.pt')
    return gate.eval()


def coverage(spans,labels,truth):
    # Oracle one-to-one coverage. No scores or validation labels enter inference.
    result = np.zeros(2,dtype=int)
    for c in {g[0] for g in truth}:
        a,b = np.array([(a,b) for l,_,_,a,b in truth if l==c]).T
        s,e = spans[labels==c].T[:,:,None].astype(float)
        ok = np.minimum(e,b)-np.maximum(s,a)>=.3*(np.maximum(e,b)-np.minimum(s,a))
        strict = ok & (np.maximum(abs(s-a),abs(e-b))<=1)
        for j,mat in enumerate((ok,strict)):
            result[j] += np.count_nonzero(maximum_bipartite_matching(csr_matrix(mat),perm_type='column')>=0)
    return result


def report(stage,events,pre,post,store,out):
    row = metrics(events,store)
    n = row['equal_fp']['tp']+30026
    ranked = sorted((e for es in events.values() for e in es),key=lambda e:-e['score'])
    keep = {id(e) for e in ranked[:n]}
    hits = set()
    strict = set()
    durations = {}
    for v,es in events.items():
        truth = store.intervals[v]
        index = {id(g):(v,j) for j,g in enumerate(truth)}
        durations.update({index[id(g)]:g[4]-g[3] for g in truth})
        for e,g,_ in v6.match_events([e for e in es if id(e) in keep],truth)[3]:
            hits.add(index[id(g)])
            if max(abs(e['start']-g[3]),abs(e['end']-g[4]))<=1:
                strict.add(index[id(g)])
    assert (len(hits),len(strict))==(row['equal_fp']['tp'],row['equal_fp']['strict_tp'])
    for limit in (.5,1):
        subset = {k for k,d in durations.items() if d<limit}
        row[f'under_{limit}s'] = dict(truth=len(subset),tp=len(hits&subset),strict_tp=len(strict&subset))
    row.update(pre_nms=pre.tolist(),post_nms=post.tolist())
    (out/f'{stage}.json').write_text(json.dumps(row,indent=2))
    print('RESULT',stage,row['equal_fp'],row['under_1s'],flush=True)
    return hits,strict


def evaluate_stage(stage,models,val,store,out,gate=None):
    events = {}
    pre = np.zeros(2,dtype=int)
    post = pre.copy()
    for v,video in val.items():
        pool,n,ranker = pool_for(stage,models,video)
        es = decode(pool,(models[2],models[4]),n,ranker,gate)
        events[v] = es
        span,label = pool['span'].numpy(),pool['label'].numpy()
        idx = [e['index'] for e in es]
        pre += coverage(span,label,store.intervals[v])
        post += coverage(span[idx],label[idx],store.intervals[v])
    name = 'F' if gate else stage
    result = report(name,events,pre,post,store,out)
    if name=='A':
        saved = json.loads((RUN/'CD.json').read_text())['D']
        row = json.loads((out/'A.json').read_text())
        assert all(saved[k]==row[k] for k in ('det_map','equal_count','equal_fp','long_strict')),row
    return result


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids)&set(val)
    store = SimpleNamespace(intervals=build_intervals(ids+val))
    out = ROOT/f'v15-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out,len(ids),len(val),flush=True)
    models = [DetectorPlus('H'),Quality(),Refine()]
    for model,path in zip(models,(ROOT/'plus/H-best.pt',RUN/'A-best.pt',RUN/'B-best.pt')):
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        model.cuda().eval()
    validation = {v:load(v,False) for v in val}
    results = {}
    for stage in 'AB':
        results[stage] = evaluate_stage(stage,models+[None]*3,validation,store,out)
    train = {v:load(v,False) for v in ids}
    models.append(fit_dense(train,store,out))
    models.extend(fit_heads(models,train,store,out))
    for stage in 'CDE':
        results[stage] = evaluate_stage(stage,models,validation,store,out)
    winner = max(results,key=lambda k:(len(results[k][1]),len(results[k][0])))
    unique = {key:[len(x-y),len(y-x),len(x&y)] for key,x,y in zip(('ordinary','strict'),results['A'],results['C'])}
    summary = dict(selected=winner,query_only_dense_only_shared=unique)
    print('F control',summary,flush=True)
    (out/'selection.json').write_text(json.dumps(summary,indent=2))
    gate = fit_gate(winner,models,train,store,out)
    evaluate_stage(winner,models,validation,store,out,gate)


if __name__=='__main__':
    main()
