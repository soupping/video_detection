"""Validation-only diagnostics on V17-B. pixi run --locked python -u localize_v20.py"""
import json
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

import localize_v15 as v15
from v20_audit import audit
from v20_probe import probe

RUN = v15.ROOT/'v19-20261224-174152'


def match(events,gt):
    return v15.v6.match_events(events,gt,.3)[3]


def attr(events,gt,paired):
    used = {id(e) for e,_,_ in paired}
    c,a,b = np.array([(c,a,b) for c,_,_,a,b in gt]).T
    result = []
    for event in events:
        if id(event) in used:
            continue
        s,t,label = event['start'],event['end'],event['class_id']
        iou = (np.minimum(b,t)-np.maximum(a,s)).clip(0)/np.maximum(np.maximum(b,t)-np.minimum(a,s),1e-8)
        same = c==label
        best = iou[same].max(initial=0)
        if best>=.3:
            reason = 'duplicate'
        elif best>=.1:
            reason = 'localization'
        elif iou.max()>=.3:
            reason = 'other_class'
        elif iou.max()>=.1:
            reason = 'mixed'
        else:
            reason = 'background'
        result.append((reason,label,t-s,bool(same.any()),float(best),float(iou.max()),event['score'],s,t,
                       int(((a<t)&(b>s)).sum())))
    return result


def independent(events,gt):
    result = {k:set() for k in ('iou_max','time_max','joint_max','time_only_available','iou_only_available')}
    for c in set(t[0] for t in gt):
        targets = [t for t in gt if t[0]==c]
        a,b = np.array([t[3:] for t in targets]).T
        x,y = np.array([(e['start'],e['end']) for e in events if e['class_id']==c]).reshape(-1,2).T[:,:,None]
        iou = np.minimum(b,y)-np.maximum(a,x)>=.3*(np.maximum(b,y)-np.minimum(a,x))
        time = np.maximum(abs(x-a),abs(y-b))<=1
        for key,mask in [('iou_max',iou),('time_max',time),('joint_max',iou&time)]:
            assignment = maximum_bipartite_matching(csr_matrix(mask),perm_type='row')
            result[key].update(id(targets[j]) for j in np.flatnonzero(assignment>=0))
        for key,mask in [('time_only_available',time.any(0)&~iou.any(0)),('iou_only_available',iou.any(0)&~time.any(0))]:
            result[key].update(id(targets[j]) for j in np.flatnonzero(mask))
    return result


def diagnostics(val,truth,names,out):
    rows = torch.load(RUN/'validation.pt',weights_only=True,map_location='cpu')
    events = {v:[dict(class_id=int(c),start=a,end=b,score=s) for c,a,b,k,s,_,_ in rows[v].tolist() if k==0] for v in val}
    assert sum(map(len,events.values()))==151993
    # Rows in the stored V19 pool are sorted by branch score. Restore V15 class-first ordering.
    for es in events.values():
        es.sort(key=lambda e:e['class_id'])
    ranked = sorted(((v,e) for v,items in events.items() for e in items),key=lambda p:-p[1]['score'])
    expected = json.loads((RUN/'A.json').read_text())['equal_fp']
    n = expected['tp']+expected['fp']
    assert ranked[n-1][1]['score']==expected['threshold']
    keep = {id(e) for _,e in ranked[:n]}
    present = {v:Counter(t[0] for t in truth[v]) for v in val}
    filtered = [(v,e) for v,e in ranked if e['class_id'] in present[v]]
    assert len(filtered)>=n
    known = {id(e) for _,e in filtered[:n]}
    hits = {key:set() for key in ('base','classes','counts','all') for key in (key,key+'_strict')}
    fp,records = [],[]
    for v,es in events.items():
        gt = truth[v]
        for j,t in enumerate(gt):
            c,_,_,a,b = t
            concurrent = sum(min(b,y)>max(a,x) for _,_,_,x,y in gt)-1
            records.append((id(t),v,j,names[c],b-a,concurrent))
        selected = [e for e in es if id(e) in keep]
        quotas = present[v].copy()
        exact = []
        for e in es:
            c = e['class_id']
            if quotas[c]>0:
                exact.append(e)
                quotas[c] -= 1
        for tag,items in [('base',selected),('classes',[e for e in es if id(e) in known]),('counts',exact),('all',es)]:
            pairs = match(items,gt)
            hits[tag].update(id(t) for _,t,_ in pairs)
            hits[tag+'_strict'].update(id(t) for e,t,_ in pairs if max(abs(t[3]-e['start']),abs(t[4]-e['end']))<=1)
            if tag=='base':
                fp.extend((v,*entry) for entry in attr(items,gt,pairs))
        for key,matched in independent(selected,gt).items():
            hits.setdefault(key,set()).update(matched)
    assert (len(hits['base']),len(hits['base_strict']),len(fp))==(3028,2427,30026)
    for c,name in enumerate(names):
        part = [r for r in records if r[3]==name]
        if part:
            row = expected['by_class'][str(c)]
            assert [sum(r[0] in hits[t] for r in part) for t in ('base','base_strict')]==[row['tp'],row['strict_tp']]
    print('hits',{k:len(h) for k,h in hits.items()},'known candidates',len(filtered),flush=True)
    print('FP',Counter(r[1] for r in fp),'absent',sum(not r[4] for r in fp),'no overlap',sum(r[-1]==0 for r in fp),flush=True)
    (out/'D.json').write_text(json.dumps(dict(columns=['video','reason','class','duration','present','same_iou','max_iou','score','start','end','overlaps'],rows=fp)))
    return records,{k:np.array([r[0] in h for r in records]) for k,h in hits.items()}


def summarize(records,hits,probe_results,out):
    ranks,delta,valid = probe_results
    d = np.array([r[4] for r in records])
    overlap = np.array([r[5] for r in records])
    cls = np.array([r[3] for r in records])
    groups = {'overall':d>0,'isolated':overlap==0,'one_other':overlap==1,'two_plus':overlap>=2,
              'missed':~hits['base'],'found':hits['base'],'ultra_missed':(d<.5)&~hits['base']}
    for l,r in zip((0,.5,1,2,4,8),(.5,1,2,4,8,np.inf)):
        groups[f'{l}-{r}'] = (d>=l)&(d<r)
    groups.update({f'class:{c}':cls==c for c in sorted(set(cls))})
    report = {}
    for key,m in groups.items():
        subset = valid&m
        row = dict(n=int(m.sum()),paired=int(subset.sum()),**{k:int(x[m].sum()) for k,x in hits.items()})
        for k in (1,3,5):
            row[f'top{k}'] = round(100*(ranks[:,m]<=k).mean(),2)
        row['win'] = round(100*(delta[:,subset]>0).mean(),2) if subset.any() else None
        report[key] = row
        if not key.startswith('class:'):
            print(key,row,flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    (out/'instances.json').write_text(json.dumps([dict(video=v,index=j,label=c,length=d,others=n,**{k:bool(x[i]) for k,x in hits.items()}) for i,(_,v,j,c,d,n) in enumerate(records)]))


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(v15.SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert len(ids)==159 and len(val)==40 and set(ids).isdisjoint(val)
    names,_ = v15.v6.load_class_intervals()
    truth = v15.build_intervals(ids+val)
    out = v15.ROOT/'v20-diagnostics'
    out.mkdir(exist_ok=True)
    print(out,flush=True)
    audit(split,truth,names,out)
    records,hits = diagnostics(val,truth,names,out)
    cache = torch.load(v15.ROOT/'v18-v17b-validation.pt',weights_only=True,map_location='cpu')
    summarize(records,hits,probe(split,truth,cache,out),out)


if __name__=='__main__':
    main()
