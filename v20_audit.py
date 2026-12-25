import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from localize_real import VIDEOS
from localize_v3 import ANNOTATIONS
from localize_v12plus import v6,load


def timeline(v):
    path = VIDEOS/f'{v}.mp4'
    pts = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'packet=pts_time','-of','csv=p=0',str(path)],text=True)
    times = np.sort([float(line.split(',')[0]) for line in pts.splitlines() if line.strip()])
    x,step,duration = load(v,False)
    original = torch.load(v6.MT.with_name(v6.MT.name+'_B-tsm16')/f'{v}.pt',weights_only=False,map_location='cpu')['times']
    frame = step/4
    delta = times-np.arange(len(times))*frame
    return dict(step=step,duration=duration,n=len(x),frames=len(times),first=float(times[0]),
                mismatched=round(duration/frame)!=len(times) or len(x)!=(len(times)+3)//4,
                max_drift=float(np.abs(delta).max()),tsm_drift=float(np.abs(original/frame-np.round(original/frame)).max()*frame))


def audit(split,truth,names,out):
    raw = {v:[] for v in truth}
    for c,name in enumerate(names):
        for line in (ANNOTATIONS/f'{name}.txt').read_text().splitlines():
            row = line.split()
            if row and row[0] in raw:
                raw[row[0]].append((c,float(row[1]),float(row[2])))
    with ThreadPoolExecutor(max_workers=4) as pool:
        clocks = dict(zip(raw,pool.map(timeline,raw)))
    report = {}
    for part in ('train','val'):
        counts = Counter()
        missing = []
        for v in split[part]:
            clock = clocks[v]
            s,d = clock['step'],clock['duration']
            centers = (np.arange(clock['n'])+.5)*s
            used = Counter((c,a,b) for c,_,_,a,b in truth[v])
            original = Counter(raw[v])
            assert not used-original
            counts['raw'] += len(raw[v])
            counts['used'] += sum(used.values())
            counts['exact_duplicates'] += len(raw[v])-len(original)
            counts['mismatched'] += clock['mismatched']
            counts['drift_over_frame'] += clock['max_drift']>s/4
            counts['drift_over_100ms'] += clock['max_drift']>.1
            missing.extend((v,names[c],a,b) for c,a,b in (original-used).elements())
            for c,a,b in raw[v]:
                counts['invalid'] += b<=a
                counts['outside'] += a<0 or b>d+1e-6
                counts['outside_frame'] += a< -s/4 or b>d+s/4
                counts['outside_1s'] += a< -1 or b>d+1
                counts['fully_outside'] += a>=d or b<=0
                n = np.searchsorted(centers,b,'right')-np.searchsorted(centers,a)
                for key in (['all','ultra'] if b-a<.5 else ['all']):
                    counts[f'{key}_centers_{min(3,n)}'] += 1
        report[part] = dict(counts=counts,missing=missing,max_drift=max(clocks[v]['max_drift'] for v in split[part]))
        print(part,counts,'missing',missing[:4],'drift',report[part]['max_drift'],flush=True)
    (out/'A.json').write_text(json.dumps(dict(summary=report,clocks=clocks),indent=2))
