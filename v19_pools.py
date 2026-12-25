"""Build comparable three-branch pools without fitting a detector on its held-out videos."""
import json
import random
from types import SimpleNamespace

import torch

import localize_v15 as v15
import localize_v18 as v18
from localize_v12 import windows
from localize_v12plus import class_weights
from v18_train import dataset, detector, fit, proposals

RUN = v15.ROOT/'v18-20261224-152605'
KINDS = v18.BRANCHES['F']


def validation(val):
    models = v18.baseline()
    events = {'global':v18.detect('global',models[3],v18.validation_inputs(val,models),models)}
    for kind in KINDS[1:]:
        net = detector(kind,42)
        net.load_state_dict(torch.load(RUN/f'{kind}.pt',map_location='cpu',weights_only=True))
        events[kind] = v18.detect(kind,net.eval(),dataset(val,kind),models)
    return events


def query_head(data,truth,epochs,*,model=None):
    if model is None:
        torch.manual_seed(42)
        model = v15.DetectorPlus('H').cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0001)
    weights = class_weights(truth,data)
    chunks = list(windows(data,200))
    for epoch in range(epochs):
        random.Random(42+epoch).shuffle(chunks)
        for j,(v,i,start,end) in enumerate(chunks):
            gt = [(c,max(start,a)-start,min(end,b)-start) for c,_,_,a,b in truth[v] if a<end and b>start]
            gt = torch.tensor(gt,dtype=torch.float32,device='cuda').reshape(-1,3)
            output = model(data[v][0][i:i+256].cuda().float())
            loss = model.loss(output,gt[:,0].long(),gt[:,1:]/(end-start),end-start,
                              class_weights=weights,short_weight=.5)
            (loss/min(8,len(chunks)-j//8*8)).backward()
            if (j+1)%8==0 or j+1==len(chunks):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if epoch==0 and j==7:
                    print('first query update',float(loss.detach()),flush=True)
        print('query epoch',epoch+1,flush=True)
    return model.eval()


def global_stack(data,truth,dense,out):
    query = query_head(data,truth,12)
    return fit_stack(query,data,truth,dense,out)


def fit_stack(query,data,truth,dense,out):
    quality,refine = v15.Quality().cuda(),v15.Refine().cuda()
    opts = [torch.optim.AdamW(net.parameters(),lr=.0003) for net in (quality,refine)]
    cache = {v:v15.candidates(query,video) for v,video in data.items()}
    for v,pool in cache.items():
        v15.targets(pool,truth[v])
    order = list(data)
    for epoch in range(10):
        random.Random(42+epoch).shuffle(order)
        for v in order:
            v15.train_video('A',quality,cache[v],opts[0])
            v15.train_video('B',refine,cache[v],opts[1])
    del cache
    models = [query,quality.eval(),refine.eval(),dense]
    models.extend(v15.fit_heads(models,data,SimpleNamespace(intervals=truth),out))
    return models


def folds(ids,truth,out):
    order = ids.copy()
    random.Random(42).shuffle(order)
    seen = set()
    for fold in range(3):
        path = out/f'fold-{fold}'
        path.mkdir()
        held = order[fold::3]
        train = sorted(set(order)-set(held))
        assert not seen.intersection(held) and not set(train).intersection(held)
        seen.update(held)
        (path/'split.json').write_text(json.dumps(dict(train=train,held=held)))
        labels = {v:truth[v] for v in train}
        events = {}
        for kind in KINDS:
            data = dataset(train,kind)
            net = fit(kind,data,train,labels,30*len(train),tag=f'OOF-{fold}')
            valid = dataset(held,kind)
            if kind=='global':
                models = global_stack(data,labels,net,path)
                events[kind] = v18.detect(kind,net,valid,models)
                del models
            else:
                events[kind] = {v:proposals(net,video) for v,video in valid.items()}
            del data,valid,net
        print('OOF complete',fold,len(held),flush=True)
        yield events
    assert seen==set(ids)
