"""pixi run --locked python -u localize_v14.py"""
import json
from datetime import datetime
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from evaluate_v13_cd import RUN, fixed_hits, selective
from localize_v13 import (ROOT, SPLIT, DetectorPlus, Quality, Refine, build_intervals,
                          candidates, load, metrics, predict, targets)
from v12_streams import prepare


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.classes = nn.Embedding(65, 16)
        self.net = nn.Sequential(nn.Linear(256+16+6, 96), nn.LayerNorm(96), nn.GELU(),
                                 nn.Dropout(.2), nn.Linear(96, 2))

    def forward(self, features, labels):
        return self.net(torch.cat((features, self.classes(labels)), 1))


def choose(original, refined, decisions):
    mixed = torch.where(decisions, refined, original)
    return torch.where(mixed.diff() > 0, mixed, original)


@torch.no_grad()
def inputs(models, video, scale):
    detector, quality, refine = models
    cache = candidates(detector, video, scale)
    ranked = predict('A', quality, cache, None)
    adjusted = predict('B', refine, cache, ranked)
    idx = torch.tensor([e['index'] for e in ranked])
    old = cache['span'][idx]
    new = torch.tensor([(e['start'], e['end']) for e in adjusted])
    shift = new-old
    features = torch.cat((cache['query'][idx].float(), old.diff().log1p(), new.diff().log1p(),
                          shift, cache['score'][idx,None], torch.tensor([[e['score']] for e in ranked])), 1)
    return ranked, adjusted, features, cache['label'][idx], old, new


def supervision(old, new, labels, truth):
    cache = dict(span=old, label=labels)
    targets(cache, truth)
    matched = cache['quality'][:,0] >= .3
    before = (old-cache['gt']).abs()
    after = (new-cache['gt']).abs()
    # A crossing of the one-second tolerance matters more than a sub-frame change.
    gain = (before>1).float()-(after>1).float() + .25*(before-after).clamp(-1,1)
    return matched, gain


def train_gate(models, ids, store, out):
    samples = []
    for v in ids:
        _, _, x, labels, old, new = inputs(models, load(v,False), 1)
        keep, gain = supervision(old, new, labels, store.intervals[v])
        samples.append((x[keep], labels[keep], gain[keep]))
    x, labels, gain = (torch.cat(t).cuda() for t in zip(*samples))
    del samples
    print('training candidates', len(x), flush=True)
    torch.manual_seed(42)
    gate = Gate().cuda()
    opt = torch.optim.AdamW(gate.parameters(), lr=.0005)
    for epoch in range(1,21):
        total = torch.zeros((), device='cuda')
        for idx in torch.randperm(len(x),device='cuda').split(1024):
            logits = gate(x[idx], labels[idx])
            loss = F.binary_cross_entropy_with_logits(logits, (gain[idx]>0).float(), weight=gain[idx].abs())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(gate.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(idx)
        if epoch%5==0:
            print('gate',epoch,total.item()/len(x),flush=True)
    torch.save(gate.state_dict(),out/'gate.pt')
    return gate.eval()


@torch.no_grad()
def evaluate(models, gate, val, store, scale, out):
    store = SimpleNamespace(intervals={v:store.intervals[v] for v in val})
    fixed, adaptive = {}, {}
    counts = torch.zeros(4,dtype=torch.long)
    for v in val:
        video = load(v,False)
        if scale==2:
            dense = torch.load(ROOT/'stride2'/f'{v}.pt',map_location='cpu',weights_only=True)
            assert dense[1]*2==video[1] and dense[2]==video[2] and len(dense[0]) in (2*len(video[0]),2*len(video[0])-1)
            video = dense
        ranked, adjusted, x, labels, old, new = inputs(models,video,scale)
        fixed[v] = selective(ranked,adjusted)
        decisions = gate(x.cuda(),labels.cuda()).cpu()>0
        counts += torch.bincount(decisions[:,0].long()+2*decisions[:,1],minlength=4)
        spans = choose(old,new,decisions)
        adaptive[v] = [dict(e,start=s,end=b) for e,(s,b) in zip(ranked,spans.tolist(),strict=True)]
    print('gate neither/start/end/both',counts.tolist(),flush=True)
    for stage,events in zip(('baseline','A') if scale==1 else ('B','C'), (fixed,adaptive)):
        result = metrics(events,store)
        if stage=='baseline':
            reference = json.loads((RUN/'CD.json').read_text())['D']
            assert all(reference[k]==v for k,v in result.items()), result
        hits, strict = fixed_hits(events,store)
        for name,left,right in [('short',0,1),('medium',1,4),('long',4,float('inf'))]:
            ids = {id(t) for items in store.intervals.values() for t in items if left<=t[4]-t[3]<right}
            result[name] = dict(truth=len(ids),tp=len(ids & hits),strict_tp=len(ids & strict))
        for field in ('truth','tp','strict_tp'):
            assert sum(result[group][field] for group in ('short','medium','long')) == result['equal_count'][field]
        (out/f'{stage}.json').write_text(json.dumps(result,indent=2))
        print(stage,result['equal_fp'],result['short'],result['long'],flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids)&set(val)
    out = ROOT/f'v14-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out, len(ids), len(val), flush=True)
    store = SimpleNamespace(intervals=build_intervals(ids+val))
    models = DetectorPlus('H'), Quality(), Refine()
    for model,path in zip(models,(ROOT/'plus/H-best.pt',RUN/'A-best.pt',RUN/'B-best.pt')):
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
        model.cuda().eval()
    gate = train_gate(models,ids,store,out)
    evaluate(models,gate,val,store,1,out)
    # No training consumes stride-2 inputs: evaluate both policies on identical dense features.
    prepare(val,stride=2)
    evaluate(models,gate,val,store,2,out)


if __name__=='__main__':
    main()
