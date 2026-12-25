"""pixi run --locked python -u localize_v22.py [--resume RUN_DIR]"""
import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

import localize_v15 as v15
from localize_v17 import split_i3d,stream
from localize_v18 import detect,report
from localize_v21 import extract
from v12_streams import ROOT,SPLIT,backbones
from v18_train import dataset,detector,proposals
from v19_pools import query_head,fit_stack
from v21_features import Arm,TemporalHead
from v22_queries import Dynamic,STAGES

V21 = ROOT/'v21-20261224-190343'
EPOCHS = 12


def adapted(ids,val):
    # The frozen V21-F adapter runs on the complete video, not on detection windows.
    folder = V21/'pooled-F'
    folder.mkdir(exist_ok=True)
    batches = [(ids,16),(val,64)]
    missing_batches = [([v for v in videos if not (folder/f'{v}-{batch}.pt').exists()],batch)
                       for videos,batch in batches]
    if any(missing for missing,_ in missing_batches):
        prefixes,tails = split_i3d(backbones())
        arm = Arm('F',tails,TemporalHead().cuda())
        state = torch.load(V21/'F.pt',weights_only=True,map_location='cpu')
        assert state['tag']=='F' and state['steps']==3180
        arm.head.load_state_dict(state['head'])
        arm.tails.load_state_dict(state['tails'])
        arm.head.eval()
        with TemporaryDirectory(dir=ROOT) as tmp:
            for missing,batch in missing_batches:
                if not missing:
                    continue
                for j,item in enumerate(stream(missing,prefixes,Path(tmp),None),1):
                    v = item[0]
                    features = extract([arm],[item],batch)['F'][v]
                    path = folder/f'{v}-{batch}.tmp'
                    torch.save(features,path)
                    path.replace(path.with_suffix('.pt'))
                    if j==1 or j%40==0 or j==len(missing):
                        print('V21-F features',j,len(missing),flush=True)
    return tuple({v:torch.load(folder/f'{v}-{batch}.pt',map_location='cpu',weights_only=True,mmap=True)
                  for v in videos} for videos,batch in batches)


def dense_control(source,valid,store):
    # A and F already have paired dense heads (same initialization and 3180 updates).
    dense = detector('global',42).eval()
    dense.load_state_dict(torch.load(V21/source/'detector.pt',map_location='cpu',weights_only=True))
    expected = json.loads((V21/source/f'V21-{source}.json').read_text())
    row = v15.metrics({v:proposals(dense,x) for v,x in valid.items()},store)
    for key in ('equal_count','equal_fp'):
        for metric in ('tp','strict_tp','fp'):
            assert row[key][metric]==expected[key][metric],(source,key,metric,row[key])
    print('dense control',source,row['equal_fp'],flush=True)
    return dense


def train_stage(tag,data,truth,dense,path,epochs=EPOCHS):
    path.mkdir(exist_ok=True)
    config = STAGES[tag]
    torch.manual_seed(42)
    query = Dynamic(config).cuda()
    checkpoint = path/'query.pt'
    if checkpoint.exists():
        query.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        query.eval()
    else:
        torch.manual_seed(42)
        query_head(data,truth,epochs,model=query)
        torch.save(query.state_dict(),path/'query.tmp')
        (path/'query.tmp').replace(checkpoint)
    torch.manual_seed(42)
    models = fit_stack(query,data,truth,dense,path)
    torch.save(models[1].state_dict(),path/'quality.pt')
    torch.save(models[2].state_dict(),path/'refine.pt')
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',type=Path)
    resume = parser.parse_args().resume
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert len(set(ids))==159 and len(set(val))==40 and set(ids).isdisjoint(val)
    truth = v15.build_intervals(ids)
    store = SimpleNamespace(intervals=v15.build_intervals(val))
    out = resume or ROOT/f'v22-{datetime.now():%Y%m%d-%H%M%S}'
    config = dict(epochs=EPOCHS,source=str(V21),stages={t:asdict(c) for t,c in STAGES.items()},train=ids,val=val)
    if resume:
        assert json.loads((out/'config.json').read_text())==config
    else:
        out.mkdir()
        (out/'config.json').write_text(json.dumps(config,indent=2))
    print('V22',out,flush=True)
    reference = None
    for source,tags in [('A',['A']),('F',list(STAGES)[1:])]:
        if source=='A':
            data = dataset(ids,'global')
            valid = torch.load(ROOT/'v18-v17b-validation.pt',map_location='cpu',weights_only=True)
        else:
            data,valid = adapted(ids,val)
        assert set(valid)==set(val) and set(data)==set(ids)
        dense = dense_control(source,valid,store)
        for tag in tags:
            path = out/tag
            saved = path/'matches.pt'
            if saved.exists():
                hits = torch.load(saved,weights_only=True)
            else:
                print('START',tag,STAGES[tag],flush=True)
                models = train_stage(tag,data,truth,dense,path)
                events = detect('global',dense,valid,models)
                hits = report('V22-'+tag,events,store,out,reference)
                torch.save(hits,path/'matches.tmp')
                (path/'matches.tmp').replace(saved)
                del models,events
            if tag in ('A','B200'):
                reference = hits
        del data,valid,dense
    print('V22 complete',out,flush=True)


if __name__=='__main__':
    main()
