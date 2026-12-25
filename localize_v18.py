"""pixi run --locked python -u localize_v18.py. Never loads test videos."""
import copy
import json
from collections import defaultdict
from datetime import datetime
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import localize_v15 as v15
from localize_v13 import metrics
from localize_v16 import frozen
from localize_v17 import Arm, backbones, split_i3d, stream
from v18_features import prepare
from v18_train import dataset, fit, mine, nested, proposals

BASE = v15.ROOT/'v17-20261224-131340'
BRANCHES = {'A':('global',),'B':('short',),'C':('global','short'),
            'D':('people',),'E':('global','people'),'F':('global','short','people')}


def baseline():
    models = frozen()
    state = torch.load(BASE/'B.pt',map_location='cpu',weights_only=True)
    assert state['stage']=='B' and state['steps']==723
    models[0].load_state_dict(state['query'])
    models[3].load_state_dict(state['dense'])
    return models


@torch.no_grad()
def validation_inputs(ids,models):
    # Reproduce V17's half-precision prefix/64-clip tail split exactly.
    path = v15.ROOT/'v18-v17b-validation.pt'
    if path.exists():
        return torch.load(path,weights_only=True,map_location='cpu')
    prefixes,tails = split_i3d(backbones())
    arm = Arm('B',models,tails)
    data = {}
    with TemporaryDirectory(dir=v15.ROOT) as tmp:
        for v,features,step,duration in stream(ids,prefixes,Path(tmp),None):
            x = torch.cat([arm.features(chunk.cuda()).half().cpu() for chunk in features.split(64)])
            data[v] = x,step,duration
    assert set(data)==set(ids)
    torch.save(data,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    return data


def detect(kind,net,data,models):
    if kind!='global':
        return {v:proposals(net,video) for v,video in data.items()}
    current = models.copy()
    current[3] = net
    events = {}
    for v,video in data.items():
        pool,n,ranker = v15.pool_for('E',current,video)
        events[v] = v15.decode(pool,(current[2],current[4]),n,ranker)
    return events


def fusion(events,branches):
    if len(branches)==1:
        return events[branches[0]]
    # Rank fusion keeps each branch's internal ordering without comparing logits
    # from separately trained classifiers. No GT or validation-fitted threshold.
    groups = defaultdict(list)
    for kind in branches:
        weight = 1. if kind=='global' else .25
        ranked = sorted(((v,e) for v,items in events[kind].items() for e in items),key=lambda p:-p[1]['score'])
        for rank,(v,e) in enumerate(ranked,1):
            groups[v,e['class_id']].append((e['start'],e['end'],weight/rank))
    result = {v:[] for v in events[branches[0]]}
    for (v,c),items in groups.items():
        arr = np.asarray(items)
        result[v].extend(v15.v6.suppress(c,arr[:,:2],arr[:,2],0.5e-12,False))
    return result


def breakdown(events,truth,n,reference):
    ranked = sorted((e for es in events.values() for e in es),key=lambda e:-e['score'])
    keep = {id(e) for e in ranked[:n]}
    hits,strict = set(),set()
    duration,classes = {},{}
    for v,es in events.items():
        keys = {id(g):(v,j) for j,g in enumerate(truth[v])}
        for g in truth[v]:
            duration[keys[id(g)]] = g[4]-g[3]
            classes[keys[id(g)]] = g[0]
        for e,t,_ in v15.v6.match_events([e for e in es if id(e) in keep],truth[v])[3]:
            key = keys[id(t)]
            hits.add(key)
            if max(abs(e['start']-t[3]),abs(e['end']-t[4]))<=1:
                strict.add(key)
    def counts(subset):
        return dict(truth=len(subset),tp=len(hits&subset),strict_tp=len(strict&subset),
                    recall=round(100*len(hits&subset)/len(subset),2),
                    recall_1s=round(100*len(strict&subset)/len(subset),2))
    details = {str(c):counts({k for k in classes if classes[k]==c}) for c in sorted(set(classes.values()))}
    bins = {key:counts({k for k,d in duration.items() if a<=d<b}) for key,a,b in
            [('<0.5',0,.5),('0.5-1',.5,1),('<1',0,1),('1-2',1,2),('2-4',2,4),('4-8',4,8),('8+',8,float('inf'))]}
    row = dict(by_class=details,by_duration=bins)
    if reference is not None:
        for name,new,old in zip(('ordinary','strict'),(hits,strict),reference):
            row[name] = dict(gained=len(new-old),lost=len(old-new),shared=len(new&old))
    return row,(hits,strict)


def report(tag,events,store,out,reference=None):
    row = metrics(events,store)
    if tag=='A':
        expected = json.loads((BASE/'B.json').read_text())
        assert all(expected[k]==v for k,v in row.items()),row
    found = {}
    for budget in ('equal_fp','equal_count'):
        r = row[budget]
        extra,found[budget] = breakdown(events,store.intervals,r['tp']+r['fp'],reference[budget] if reference else None)
        assert [len(x) for x in found[budget]]==[r['tp'],r['strict_tp']]
        r.update(extra)
    (out/f'{tag}.json').write_text(json.dumps(row,indent=2))
    r = row['equal_fp']
    print('RESULT',tag,'mAP',row['det_map'],'recall',r['recall'],'strict',r['recall_1s'],
          'short',r['by_duration']['<1']['recall'],r.get('ordinary'),flush=True)
    return found


def learning_curve(ids,truth,train,val,store,out,reference):
    # Only the original Kinetics inputs are reused; no trained MultiTHUMOS weights.
    for seed in (42,43,44):
        order = nested(ids,truth,seed)
        for ratio in (25,50,75,100):
            subset = order[:round(len(ids)*ratio/100)]
            tag = f'scale-{seed}-{ratio}'
            net = fit('global',train,subset,truth,20*len(ids),seed,tag=tag)
            torch.save(dict(model=net.state_dict(),ids=subset,seed=seed),out/f'{tag}.pt')
            events = {v:proposals(net,x) for v,x in val.items()}
            report(tag,events,store,out,reference)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(v15.SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert len(ids)==159 and len(val)==40 and not set(ids)&set(val)
    out = v15.ROOT/f'v18-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print('V18',out,flush=True)
    names,_ = v15.v6.load_class_intervals()
    (out/'classes.json').write_text(json.dumps(names))
    train_truth = v15.build_intervals(ids)
    store = SimpleNamespace(intervals=v15.build_intervals(val))
    models = baseline()
    nets = {'global':models[3]}
    train = {'global':dataset(ids,'global')}
    valid = {'global':validation_inputs(val,models)}
    events = {'global':detect('global',nets['global'],valid['global'],models)}
    ref = report('A',events['global'],store,out)
    scores = {'A':ref}
    learning_curve(ids,train_truth,train['global'],valid['global'],store,out,ref)
    prepare(ids+val)
    for kind,tags in [('short','BC'),('people','DEF')]:
        train[kind],valid[kind] = dataset(ids,kind),dataset(val,kind)
        net = fit(kind,train[kind],ids,train_truth,30*len(ids),tag=tags[0])
        nets[kind] = net
        torch.save(net.state_dict(),out/f'{kind}.pt')
        events[kind] = detect(kind,net,valid[kind],models)
        for tag in tags:
            scores[tag] = report(tag,fusion(events,BRANCHES[tag]),store,out,ref)
    winner = max(scores,key=lambda k:tuple(map(len,scores[k]['equal_fp'])))
    print('G control',winner,flush=True)
    (out/'selection.json').write_text(json.dumps(dict(winner=winner)))
    normal,mined = {},{}
    for kind in BRANCHES[winner]:
        hard = mine(kind,train[kind],ids,train_truth)
        (out/f'hard-{kind}.json').write_text(json.dumps(hard))
        for target,tag,focus in [(normal,'G-control',None),(mined,'G',hard)]:
            net = fit(kind,train[kind],ids,train_truth,5*len(ids),hard=focus,net=copy.deepcopy(nets[kind]),tag=tag)
            torch.save(net.state_dict(),out/f'{tag}-{kind}.pt')
            target[kind] = detect(kind,net,valid[kind],models)
    for tag,group in [('G-control',normal),('G',mined)]:
        report(tag,fusion(group,BRANCHES[winner]),store,out,ref)


if __name__=='__main__':
    main()
