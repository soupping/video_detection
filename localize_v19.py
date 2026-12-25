"""pixi run --locked python -u localize_v19.py"""
import json
from datetime import datetime
from types import SimpleNamespace

import torch

import localize_v15 as v15
import localize_v18 as v18
from v18_train import dataset
from v19_center import paired, short_events
from v19_pools import KINDS, RUN, folds, validation
from v19_select import decode, features, scores, tables, train_selector


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(v15.SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert len(set(ids))==159 and len(set(val))==40 and set(ids).isdisjoint(val)
    out = v15.ROOT/f'v19-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print('V19',out,flush=True)
    store = SimpleNamespace(intervals=v15.build_intervals(val))
    events = validation(val)
    ref = v18.report('A',events['global'],store,out)
    v18.report('B',v18.fusion(events,KINDS),store,out,ref)
    for tag,prior in [('A','A'),('B','F')]:
        assert json.loads((out/f'{tag}.json').read_text())==json.loads((RUN/f'{prior}.json').read_text())
    fixed = tables(events)
    assert sum(map(len,fixed.values()))==366664
    torch.save({v:torch.from_numpy(rows) for v,rows in fixed.items()},out/'validation.pt')
    inputs = {v:features(rows) for v,rows in fixed.items()}
    truth = v15.build_intervals(ids)
    samples = {}
    for predictions in folds(ids,truth,out):
        for v,rows in tables(predictions).items():
            samples[v] = features(rows,truth[v])
    assert set(samples)==set(ids)
    torch.save(samples,out/'train.pt')
    # Use the same expected retention fraction in every training batch, never validation labels.
    fraction = 32701/sum(map(len,fixed.values()))
    for tag in ('C','D','E','F','G0'):
        net = train_selector(tag,samples,fraction,out)
        rank = scores(net,inputs)
        if tag=='F':
            boundary = rank
            selected = decode(fixed,boundary=boundary)
        else:
            selected = decode(fixed,ranking=rank)
        v18.report(tag,selected,store,out,ref)
    v18.report('G',decode(fixed,ranking=rank,boundary=boundary),store,out,ref)
    del samples,inputs
    train,valid = dataset(ids,'short'),dataset(val,'short')
    for tag,net in paired(train,truth,out):
        short = short_events(net,valid)
        merged = v18.fusion({'global':events['global'],'short':short},('global','short'))
        v18.report(tag,merged,store,out,ref)
    print('V19 complete',out,flush=True)


if __name__=='__main__':
    main()
