"""pixi run --locked python -u localize_v21.py. V21 A-F; train/validation only."""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import localize_v15 as v15
from localize_v17 import EPOCHS, split_i3d, stream
from localize_v18 import report
from v12_streams import ROOT, SPLIT, backbones
from v18_train import dataset, detector, fit, nested, proposals
from v20_probe import probe
from v21_features import Arm, TemporalHead, train

V20 = ROOT/'v20-diagnostics'


@torch.no_grad()
def extract(arms,source,batch):
    result = {arm.tag:{} for arm in arms}
    for j,(v,mid,step,duration) in enumerate(source,1):
        # One transfer per chunk. Apply the temporal adapter to the whole video
        # so evaluation has no artificial transitions at chunk boundaries.
        pooled = {arm.tag:[] for arm in arms}
        for part in mid.split(batch):
            x = part.cuda()
            for arm in arms:
                pooled[arm.tag].append(arm.pooled(x))
        for arm in arms:
            features = arm.head.encode(torch.cat(pooled[arm.tag])).half().cpu()
            assert features.isfinite().all()
            result[arm.tag][v] = features,step,duration
        if j%40==0:
            print('extract',j,flush=True)
    return result


def evaluate(tag,split,truth,train_data,valid,out,reference=None):
    ids,val = split['train'],split['val']
    assert set(train_data)==set(ids) and set(valid)==set(val)
    path = out/tag
    path.mkdir(exist_ok=True)
    ranks,delta,valid_pair = probe(split,truth,valid,path,train_cache=train_data)
    records = json.loads((V20/'instances.json').read_text())
    assert [(r['video'],r['index']) for r in records]==[(v,i) for v in val for i in range(len(truth[v]))]
    missed = np.array([not r['base'] for r in records])
    assert missed.sum()==659
    lengths = np.array([r['length'] for r in records])
    groups = {'all':lengths>0,'missed':missed,'short':lengths<1,'ultra':lengths<.5,
              'ultra_missed':missed&(lengths<.5),'long':lengths>=4}
    stats = {}
    for name,mask in groups.items():
        paired = mask&valid_pair
        row = {f'top{k}':round(float((ranks[:,mask]<=k).mean()*100),2) for k in (1,3,5)}
        row.update(n=int(mask.sum()),paired=int(paired.sum()),win=round(float((delta[:,paired]>0).mean()*100),2))
        stats[name] = row
    (path/'probe.json').write_text(json.dumps(stats,indent=2))
    print('PROBE',tag,stats['all'],stats['missed'],flush=True)
    # Keep the V18 scale-42-100 detector, augmentation schedule and update count fixed.
    order = nested(ids,truth,42)
    net = fit('global',train_data,order,truth,20*len(ids),42,tag=tag)
    torch.save(net.state_dict(),path/'detector.pt')
    events = {v:proposals(net,valid[v]) for v in val}
    store = SimpleNamespace(intervals={v:truth[v] for v in val})
    found = report('V21-'+tag,events,store,path,reference)
    old = {(r['video'],r['index']) for r in records if not r['base']}
    recovered = {budget:dict(tp=len(h&old),strict=len(s&old)) for budget,(h,s) in found.items()}
    (path/'recovered.json').write_text(json.dumps(recovered,indent=2))
    print('RECOVERED',tag,recovered,flush=True)
    return found


def restore(out,tails):
    arms = []
    head = TemporalHead().cuda()
    for tag in 'BCDEF':
        state = torch.load(out/f'{tag}.pt',map_location='cpu',weights_only=True)
        assert state['tag']==tag and state['epoch']==EPOCHS
        arm = Arm(tag,tails,head)
        arm.head.load_state_dict(state['head'])
        arm.tails.load_state_dict(state['tails'])
        arm.steps = state['steps']
        arms.append(arm)
    assert len({arm.steps for arm in arms})==1
    print('Restored BCDEF',arms[0].steps,flush=True)
    return arms


def replay(out,val,truth,cache,work):
    net = detector('global',42)
    net.load_state_dict(torch.load(out/'A/detector.pt',map_location='cpu',weights_only=True))
    net.eval()
    events = {v:proposals(net,cache[v]) for v in val}
    ref = report('V21-A',events,SimpleNamespace(intervals={v:truth[v] for v in val}),work)
    assert json.loads((work/'V21-A.json').read_text())==json.loads((out/'A/V21-A.json').read_text())
    return ref


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert len(set(ids))==159 and len(set(val))==40 and set(ids).isdisjoint(val)
    truth = v15.build_intervals(ids+val)
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',type=Path,help='Resume evaluation from completed adaptation checkpoints')
    resume = parser.parse_args().resume
    out = resume or ROOT/f'v21-{datetime.now():%Y%m%d-%H%M%S}'
    if not resume:
        out.mkdir()
    print('V21',out,flush=True)
    prefixes,tails = split_i3d(backbones())
    with TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        cache = torch.load(ROOT/'v18-v17b-validation.pt',weights_only=True,map_location='cpu')
        if resume:
            arms = restore(out,tails)
            ref = replay(out,val,truth,cache,work)
        else:
            ref = evaluate('A',split,truth,dataset(ids,'global'),cache,out)
            arms = train(ids,{v:truth[v] for v in ids},prefixes,tails,work,out)
            shutil.rmtree(work/'prefix')
        del cache
        for arm in arms:
            arm.head.eval()
        training = extract(arms,stream(ids,prefixes,work,None),16)
        validation = extract(arms,stream(val,prefixes,work,None),64)
    del arms,prefixes,tails
    for tag in 'BCDEF':
        if not (out/tag/'recovered.json').exists():
            evaluate(tag,split,truth,training[tag],validation[tag],out,ref)
        del training[tag],validation[tag]
    print('V21 complete',out,flush=True)


if __name__=='__main__':
    main()
