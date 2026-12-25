"""pixi run --locked python -u localize_v17.py: V15-E frozen baseline and four controlled fine-tunes."""
import copy
import json
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

import localize_v15 as v15
from localize_v12 import windows
from localize_v12plus import class_weights
from localize_v16 import BASE, frozen
from v12_streams import ROOT, SPLIT, backbones, clip_batches

EPOCHS = 3
UNFREEZE = {'B':(), 'C':(0,), 'D':(1,), 'E':(0,1)}
SHAPE = (2,832,2,7,7)


def split_i3d(models):
    prefixes,tails = [],[]
    for model in models:
        blocks = list(model.end_points)
        cut = blocks.index('Mixed_5b')
        prefixes.append(nn.Sequential(*(model.end_points[k] for k in blocks[:cut])).requires_grad_(False).eval())
        tails.append(nn.Sequential(model.Mixed_5b,model.Mixed_5c,model.avg_pool,nn.Flatten()).eval())
    return prefixes,tails


@torch.no_grad()
def prefix_batch(prefixes, clips):
    with torch.autocast('cuda',dtype=torch.float16):
        return torch.stack([m(x.contiguous()) for m,x in zip(prefixes,clips.split([3,2],1))],1).half().cpu()


def stream(ids,prefixes,work,cache,paths=None):
    # Memory-map incomplete videos; at most four are being decoded concurrently.
    pending = {}
    for v,start,fps,n,clips in clip_batches(ids,4,paths):
        path = work/f'{v}.raw'
        if not start:
            shape = ((n+3)//4,*SHAPE)
            size = 1
            for dim in shape:
                size *= dim
            if shutil.disk_usage(work).free < size*2+4*2**30:
                raise OSError('Insufficient working space for I3D prefix')
            pending[v] = torch.from_file(str(path),shared=True,size=size,dtype=torch.float16).view(shape)
        part = prefix_batch(prefixes,clips)
        pending[v][start//4:start//4+len(part)] = part
        if start+len(part)*4 < n:
            continue
        features = pending.pop(v)
        if cache is not None:
            used = sum(p.stat().st_size for p in cache.glob('*.zst'))
            if used+path.stat().st_size <= 32*2**30 and shutil.disk_usage(work).free > path.stat().st_size+12*2**30:
                tmp = cache/f'{v}.tmp'
                subprocess.run(['zstd','-q','-f','-1',str(path),'-o',str(tmp)],check=True)
                tmp.replace(cache/f'{v}.zst')
        path.unlink()
        yield v,features,4/fps,n/fps
        del features


def train_features(ids,prefixes,work,cache,epoch):
    missing = []
    for v in ids:
        path = cache/f'{v}.zst'
        if not path.exists():
            missing.append(v)
            continue
        cached,step,duration = torch.load(ROOT/f'{v}.pt',weights_only=True,map_location='meta')
        tmp = work/f'{v}.raw'
        subprocess.run(['zstd','-qd',str(path),'-o',str(tmp)],check=True)
        data = torch.from_file(str(tmp),size=tmp.stat().st_size//2,dtype=torch.float16).view(len(cached),*SHAPE)
        tmp.unlink()
        yield v,data,step,duration
        del data
    if missing:
        yield from stream(missing,prefixes,work,cache if epoch<EPOCHS else None)


class Arm:
    def __init__(self,stage,models,tails):
        self.stage = stage
        self.query = copy.deepcopy(models[0]).train()
        self.dense = copy.deepcopy(models[3]).train()
        # Keep running BN statistics frozen, including for trainable blocks.
        self.tails = nn.ModuleList(copy.deepcopy(tails)).eval()
        for k,net in enumerate(self.tails):
            net.requires_grad_(k in UNFREEZE[stage])
        heads = [*self.query.parameters(),*self.dense.parameters()]
        params = [p for p in self.tails.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW([dict(params=heads,lr=1e-4),dict(params=params,lr=1e-5)])
        self.steps = 0

    def features(self,intermediate):
        streams = []
        for k,net in enumerate(self.tails):
            with torch.autocast('cuda',dtype=torch.float16):
                streams.append(net(intermediate[:,k].contiguous()).float())
        return torch.cat(streams,1)

    def backward(self,x,step,seconds,gt,weights,divisor):
        features = self.features(x)
        qloss = self.query.loss(self.query(features),gt[:,0].long(),gt[:,1:]/seconds,seconds,
                                class_weights=weights,short_weight=.5)
        dloss = self.dense.loss(features,step,gt)
        loss = (qloss+dloss)/2
        (loss/divisor).backward()
        return loss.detach()

    def update(self):
        for group in self.opt.param_groups:
            if group['params']:
                nn.utils.clip_grad_norm_(group['params'],1,error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.steps += 1

    def save(self,out,epoch):
        tmp = out/f'{self.stage}.tmp'
        torch.save(dict(epoch=epoch,steps=self.steps,stage=self.stage,query=self.query.state_dict(),
                        dense=self.dense.state_dict(),tails=self.tails.state_dict()),tmp)
        tmp.replace(out/f'{self.stage}.pt')


def train_epoch(arms,source,store,weights,epoch):
    total = torch.zeros(len(arms),device='cuda')
    count = 0
    for num,(v,data,step,duration) in enumerate(source,1):
        chunks = list(windows({v:(data,step,duration)},192))
        random.Random(f'{epoch}-{v}').shuffle(chunks)
        for j,(_,i,start,end) in enumerate(chunks):
            truth = [(c,max(a,start)-start,min(b,end)-start) for c,_,_,a,b in store.intervals[v] if a<end and b>start]
            gt = torch.tensor(truth,device='cuda',dtype=torch.float32).reshape(-1,3)
            x = data[i:i+256].cuda()
            divisor = min(8,len(chunks)-j//8*8)
            for k,arm in enumerate(arms):
                # Identical dropout draw for all arms on the same training window.
                torch.cuda.manual_seed(100000*epoch+count)
                total[k] += arm.backward(x,step,end-start,gt,weights,divisor)
                if (j+1)%8==0 or j+1==len(chunks):
                    arm.update()
            count += 1
        if num==1 or num%20==0:
            print('training',epoch,num,'videos',count,'windows B C D E',(total/count).tolist(),flush=True)
    return (total/count).tolist()


@torch.no_grad()
def validate(arms,models,source,store,out):
    datasets = {arm.stage:{} for arm in arms}
    for v,data,step,duration in source:
        for arm in arms:
            features = torch.cat([arm.features(chunk.cuda()).half().cpu() for chunk in data.split(64)])
            datasets[arm.stage][v] = features,step,duration
    for arm in arms:
        tuned = models.copy()
        tuned[0],tuned[3] = arm.query.eval(),arm.dense.eval()
        v15.evaluate_stage('E',tuned,datasets[arm.stage],store,out/arm.stage)
        row = json.loads((out/arm.stage/'E.json').read_text())
        (out/f'{arm.stage}.json').write_text(json.dumps(row,indent=2))
        print('V17',arm.stage,row['equal_fp'],flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    split = json.loads(SPLIT.read_text())
    ids,val = split['train'],split['val']
    assert not set(ids)&set(val)
    store = SimpleNamespace(intervals=v15.build_intervals(ids+val))
    weights = class_weights(store.intervals,ids)
    out = ROOT/f'v17-{datetime.now():%Y%m%d-%H%M%S}'
    out.mkdir()
    print(out,len(ids),len(val),flush=True)
    models = frozen()
    (out/'A').mkdir()
    v15.evaluate_stage('E',models,{v:v15.load(v,False) for v in val},store,out/'A')
    baseline = json.loads((out/'A/E.json').read_text())
    assert baseline==json.loads((BASE/'E.json').read_text())
    (out/'A.json').write_text(json.dumps(baseline,indent=2))
    print('V17 A reproduced',baseline['equal_fp'],flush=True)
    prefixes,tails = split_i3d(backbones())
    arms = [Arm(stage,models,tails) for stage in UNFREEZE]
    for arm in arms:
        (out/arm.stage).mkdir()
    with TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        cache = work/'prefix'
        cache.mkdir()
        for epoch in range(1,EPOCHS+1):
            order = ids.copy()
            random.Random(42+epoch).shuffle(order)
            losses = train_epoch(arms,train_features(order,prefixes,work,cache,epoch),store,weights,epoch)
            for arm in arms:
                arm.save(out,epoch)
            print('epoch',epoch,'steps',arms[0].steps,losses,flush=True)
        shutil.rmtree(cache)
        validate(arms,models,stream(val,prefixes,work,None),store,out)


if __name__=='__main__':
    main()
