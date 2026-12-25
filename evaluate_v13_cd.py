"""Frozen V13 ablations: pixi run --locked python -u evaluate_v13_cd.py"""
import json
from types import SimpleNamespace

import torch

from localize_v13 import (ROOT, SPLIT, DetectorPlus, Quality, Refine, build_intervals,
                          candidates, load, metrics, predict, suppress, v6)

RUN = ROOT / 'v13-20261224-005225'


def selective(original, refined):
    return [new if old['end'] - old['start'] > 4 else old
            for old, new in zip(original, refined, strict=True)]


def fixed_hits(events, store):
    ranked = sorted((e for items in events.values() for e in items), key=lambda e: -e['score'])
    selected = {id(e) for e in ranked[:32701]}
    hits, strict = set(), set()
    for v, items in events.items():
        kept = [e for e in items if id(e) in selected]
        for e, t, _ in v6.match_events(kept, store.intervals[v])[3]:
            hits.add(id(t))
            if max(abs(e['start']-t[3]), abs(e['end']-t[4])) <= 1:
                strict.add(id(t))
    return hits, strict


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    val = json.loads(SPLIT.read_text())['val']
    store = SimpleNamespace(intervals=build_intervals(val))
    detector = DetectorPlus('H')
    detector.load_state_dict(torch.load(ROOT/'plus/H-best.pt', map_location='cpu', weights_only=True)['model'])
    detector.cuda().eval()
    quality, refine = Quality(), Refine()
    for name, net, epoch in [('A', quality, 20), ('B', refine, 10)]:
        state = torch.load(RUN/f'{name}-best.pt', map_location='cpu', weights_only=True)
        assert state['stage'] == name and state['epoch'] == epoch
        net.load_state_dict(state['model'])
        net.cuda().eval()
    events = {stage: {} for stage in 'HABCD'}
    for v in val:
        cache = candidates(detector, load(v, False))
        base = suppress(cache, cache['score'].numpy())
        a = predict('A', quality, cache, base)
        c = predict('B', refine, cache, a)
        d = selective(a, c)
        assert all((x['index'], x['score'], x['class_id']) == (y['index'], y['score'], y['class_id'])
                   for x,y in zip(a,c,strict=True))
        events['H'][v], events['A'][v] = base, a
        events['B'][v] = predict('B', refine, cache, base)
        events['C'][v], events['D'][v] = c, d
    reference = fixed_hits(events['A'], store)
    long = {id(t) for items in store.intervals.values() for t in items if t[4]-t[3] >= 4}
    results = {}
    for stage, preds in events.items():
        result = metrics(preds, store)
        if stage in 'HAB':
            saved = {'H':'H', 'A':'A-20', 'B':'B-10'}[stage]
            assert result == json.loads((RUN/f'{saved}.json').read_text()), (stage, result)
        hits, strict = fixed_hits(preds, store)
        assert len(strict & long) == result['long_strict']
        result['fixed_changes_vs_A'] = dict(gained=len(hits-reference[0]), lost=len(reference[0]-hits),
                                            strict_gained=len(strict-reference[1]), strict_lost=len(reference[1]-strict))
        results[stage] = result
        print(stage, result, flush=True)
    (RUN/'CD.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
