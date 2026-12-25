import hashlib
import json
import runpy
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from localize_real import VIDEOS

ROOT = Path.home()/'.cache/videosense-v12'
SPLIT = Path('runs/localization/v9-20261223-140327/split.json')


def asset(name, digest):
    path = ROOT/Path(name).name
    if not path.exists():
        urllib.request.urlretrieve('https://raw.githubusercontent.com/piergiaj/pytorch-i3d/master/'+name, path)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != digest:
            raise ValueError(path)
    return path


class Clips(IterableDataset):
    def __init__(self, ids, stride=4, paths=None):
        self.ids = ids
        self.margin = (16-stride)//2
        self.paths = paths or {}

    def __iter__(self):
        cv2.setNumThreads(1)
        worker = get_worker_info()
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        for v in self.ids[worker.id::worker.num_workers]:
            cap = cv2.VideoCapture(str(self.paths.get(v, VIDEOS/f'{v}.mp4')), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
            fps = cap.get(cv2.CAP_PROP_FPS)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not n or fps <= 0:
                raise ValueError(v)
            buf = []
            prev = None
            try:
                for start in range(0,n,64):
                    count = min(n-start,64)
                    while len(buf) < count+2*self.margin and start+len(buf)-self.margin < n:
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError((v,start,len(buf)))
                        frame = cv2.resize(frame,(224,224),interpolation=cv2.INTER_AREA)
                        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                        motion = np.zeros((224,224,2),np.float32) if prev is None else flow.calc(prev,gray,None)
                        prev = gray
                        encoded = np.clip(motion*6.375+127.5,0,255).round().astype(np.uint8)
                        item = np.concatenate((frame[:,:,::-1],encoded),axis=2)
                        buf.extend([item]*(self.margin+1 if not buf and start==0 else 1))
                    pad = buf+[buf[-1]]*(64+2*self.margin-len(buf))
                    yield v,start,fps,n,torch.from_numpy(np.stack(pad))
                    buf = buf[64:]
            finally:
                cap.release()


def backbones():
    cls = runpy.run_path(str(asset('pytorch_i3d.py','c322c3ca015dab5ee43e4d15707149d510b98931406c4a5d58b27934ed6777ed')))['InceptionI3d']
    models = []
    for ch, name, digest in [(3,'rgb','2609088c2e8c868187c9921c50bc225329a9057ed75e76120e0b4a397a2c7538'),(2,'flow','81c8650f33698a9ad5a81ded395a496f1363497e83e8e63ab364c7539dc740b0')]:
        model = cls(400,in_channels=ch)
        model.load_state_dict(torch.load(asset(f'models/{name}_imagenet.pt',digest),map_location='cpu',weights_only=True))
        models.append(model.cuda().eval())
    return models


def clip_batches(ids, stride, paths=None):
    for v,start,fps,n,frames in DataLoader(Clips(ids,stride,paths),batch_size=None,num_workers=4,prefetch_factor=1):
        k = min(64//stride,(n-start+stride-1)//stride)
        clips = frames.cuda().permute(3,1,2,0).unfold(3,16,stride)[:,:,:,:k].permute(3,0,4,1,2)
        for j,batch in enumerate(clips.split(16)):
            yield v,start+j*16*stride,fps,n,batch.float()/127.5-1


@torch.inference_mode()
def prepare(ids, stride=4):
    if stride not in (2,4):
        raise ValueError(stride)
    folder = ROOT if stride==4 else ROOT/'stride2'
    folder.mkdir(exist_ok=True,parents=True)
    missing = [v for v in ids if not (folder/f'{v}.pt').exists()]
    if not missing:
        return
    models = backbones()
    parts = {}
    done = 0
    for v,start,fps,n,batch in clip_batches(missing,stride):
        with torch.autocast('cuda',dtype=torch.float16):
            h = torch.cat([m.extract_features(x.contiguous()).flatten(1) for m,x in zip(models,batch.split([3,2],1))],1)
        parts.setdefault(v,[]).append(h.half().cpu())
        if start+len(batch)*stride >= n:
            features = torch.cat(parts.pop(v))
            if features.shape != ((n+stride-1)//stride,2048) or not features.isfinite().all():
                raise ValueError(v)
            tmp = folder/f'{v}.tmp'
            torch.save((features,stride/fps,n/fps),tmp)
            tmp.replace(folder/f'{v}.pt')
            done += 1
            print('I3D',done,len(missing),v,features.shape,flush=True)


if __name__ == '__main__':
    split = json.loads(SPLIT.read_text())
    prepare(split['train']+split['val'])
