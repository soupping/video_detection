"""pixi run --locked python -u localize_v16.py. Independent V15-E ablations."""
import json
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch

import localize_v15 as v15
from v16_heads import Endpoint, Ranking, Relation, neighbors, supervise

BASE = v15.ROOT/'v15-20261224-095645'


def frozen():
    models = [v15.DetectorPlus('H'),v15.Quality(),v15.Refine(),v15.Dense(),v15.Refine(),v15.Quality()]
    paths = [v15.ROOT/'plus/H-best.pt',v15.RUN/'A-best.pt',v15.RUN/'B-best.pt',
             BASE/'dense.pt',BASE/'dense-refine.pt',BASE/'joint-quality.pt']
    for j,(model,path) in enumerate(zip(models,paths,strict=True)):
        state = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'] if j<3 else state)
        model.cuda().eval()
    return models


@torch.no_grad()
def extract(models,v,truth=None):
    pool,n,ranker = v15.pool_for('E',models,v15.load(v,False))
    i = torch.arange(len(pool['score']))
    embedding = []
    hook = ranker.net[-1].register_forward_pre_hook(lambda m,args:embedding.append(args[0]))
    try:
        iou,strict = ranker(pool,i).sigmoid().cpu().unbind(1)
    finally:
        hook.remove()
    score = pool['score']*(.5+iou+strict)
    raw = pool['span']
    span = raw.clone()
    # Retain the original V13-D duration gate. The endpoint head sees refined times.
    for mask,net in [(i<n,models[2]),(i>=n,models[4])]:
        for idx in i[mask & (raw.diff().flatten()>4)].split(2048):
            if len(idx):
                span[idx] = net(pool,idx).cpu()
    x = torch.cat((embedding[0].cpu(),torch.stack((score,pool['score'],iou,strict,(i>=n).float(),
                                                 raw.diff().flatten().log1p()),1)),1)
    label = pool['label']
    near = neighbors(raw.cuda(),label.cuda(),score.cuda()).cpu().int()
    data = dict(x=x.half(),score=score,near=near,span=span)
    if truth is None:
        data.update(raw=raw,label=label)
    else:
        ids,error,best = supervise(span,label,truth)
        data.update(id=ids,error=error,iou=best,strict=(ids>=0)&(error.amax(1)<=1))
    return data


def device(data):
    return {key:(t.cuda().float() if key=='x' else t.cuda()) for key,t in data.items() if key not in ('raw','label')}


def train(samples,out):
    # No shared trainable weights. Use the same video order for all three heads.
    torch.manual_seed(42)
    heads = {'B':Ranking().cuda(),'C':Endpoint().cuda(),'D':Relation().cuda()}
    opts = {name:torch.optim.AdamW(net.parameters(),lr=.001) for name,net in heads.items()}
    for epoch in range(1,21):
        totals = torch.zeros(3,device='cuda')
        for j in torch.randperm(len(samples)).tolist():
            data = device(samples[j])
            idx = torch.randperm(len(data['score']),device='cuda')[:4096]
            for k,(name,net) in enumerate(heads.items()):
                # Pairwise ranking needs all strict matches, including rare positives.
                batch = torch.where(data['strict'])[0] if name=='B' else idx
                if not len(batch):
                    continue
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                loss = net.loss(data,batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
                opt.step()
                totals[k] += loss.detach()
        print('epoch',epoch,'B C D',(totals/len(samples)).tolist(),flush=True)
        if epoch%5==0:
            for name,net in heads.items():
                torch.save(dict(epoch=epoch,model=net.state_dict()),out/f'{name}.pt')
    return {name:net.eval() for name,net in heads.items()}


@torch.no_grad()
def evaluate(stage,active,heads,validation,store,out,pre):
    events = {}
    post = np.zeros(2,dtype=int)
    changed = 0
    for v,cache in validation.items():
        data = device(cache)
        score = data['score']
        if 'B' in active:
            score = score*heads['B'](data).exp()
        if 'D' in active:
            idx = torch.arange(len(score),device='cuda')
            context = torch.cat([heads['D'](data,part) for part in idx.split(4096)])
            score = score*(.5+context.sigmoid())
        es = v15.suppress(dict(span=cache['raw'],label=cache['label']),score.cpu().numpy())
        idx = torch.tensor([e['index'] for e in es],device='cuda')
        spans = data['span'][idx]
        if 'C' in active:
            adjusted = heads['C'].fuse(data,idx)
            changed += int((adjusted!=spans).any(1).sum())
            spans = adjusted
        events[v] = [dict(e,start=s,end=b) for e,(s,b) in zip(es,spans.tolist(),strict=True)]
        selected = idx.cpu()
        post += v15.coverage(cache['raw'][selected].numpy(),cache['label'][selected].numpy(),store.intervals[v])
    result = v15.report(stage,events,pre,post,store,out)
    if stage=='A':
        old = json.loads((BASE/'E.json').read_text())
        actual = json.loads((out/'A.json').read_text())
        assert actual==old,(actual,old)
    if 'C' in active:
        print('endpoint changes',stage,changed,flush=True)
    return result


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(v15.SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids)&set(val)
    out = v15.ROOT/f'v16-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out,len(ids),len(val),flush=True)
    store = SimpleNamespace(intervals=v15.build_intervals(ids+val))
    models = frozen()
    validation = {v:extract(models,v) for v in val}
    pre = sum(v15.coverage(c['raw'].numpy(),c['label'].numpy(),store.intervals[v]) for v,c in validation.items())
    baseline = evaluate('A','',{},validation,store,out,pre)
    samples = [extract(models,v,store.intervals[v]) for v in ids]
    del models
    heads = train(samples,out)
    del samples
    results = {name:evaluate(name,name,heads,validation,store,out,pre) for name in 'BCD'}
    chosen = ''.join(name for name,(_,strict) in results.items() if len(strict)>len(baseline[1]))
    print('E selected',chosen,flush=True)
    (out/'selection.json').write_text(json.dumps(dict(selected=chosen)))
    if len(chosen)>=2:
        evaluate('E',chosen,heads,validation,store,out,pre)
    else:
        print('Fewer than two improvements; no distinct E combination.',flush=True)


if __name__=='__main__':
    main()
