"""Two-frame samples from the source video, not interpolated I3D features."""
import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import batched_nms, roi_align

from localize_real import VIDEOS
from v12_streams import ROOT

CACHE = ROOT/'v18-people-motion'
SLOTS = 6


class Frames(IterableDataset):
    def __init__(self, ids):
        self.ids = ids

    def __iter__(self):
        worker = get_worker_info()
        cv2.setNumThreads(1)
        for v in self.ids[worker.id::worker.num_workers]:
            cap = cv2.VideoCapture(str(VIDEOS/f'{v}.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if not n or fps<=0:
                    raise ValueError(v)
                for start in range(0,n,64):
                    frames = []
                    for index in range(start,min(n,start+64)):
                        ok,frame = cap.read()
                        if not ok:
                            raise RuntimeError((v,index))
                        frames.append(cv2.resize(frame,(320,320),interpolation=cv2.INTER_AREA))
                    if len(frames)%2:
                        frames.append(frames[-1])
                    yield v,start,n,fps,torch.from_numpy(np.stack(frames))
            finally:
                cap.release()


class Tracks:
    """Two-pass IoU association; low-confidence boxes may continue but not start tracks."""
    def __init__(self):
        self.box = np.zeros((SLOTS,4),np.float32)
        self.age = np.full(SLOTS,4)
        self.ids = np.zeros(SLOTS,int)
        self.serial = 0

    def step(self, detections):
        self.age += 1
        assigned = np.full(SLOTS,-1)
        for high in (True,False):
            cand = np.flatnonzero((detections[:,4]>=.35)==high)
            active = np.flatnonzero((self.age<=3)&(assigned<0))
            if len(active) and len(cand):
                x = self.box[active,None]
                y = detections[None,cand,:4]
                inter = (np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2])).clip(0).prod(-1)
                iou = inter/np.maximum((x[...,2:]-x[...,:2]).prod(-1)+(y[...,2:]-y[...,:2]).prod(-1)-inter,1e-6)
                r,c = linear_sum_assignment(-iou)
                valid = iou[r,c]>=.3
                assigned[active[r[valid]]] = cand[c[valid]]
        free = np.flatnonzero(self.age>3)
        fresh = [j for j in np.flatnonzero(detections[:,4]>=.35) if j not in assigned]
        for slot,j in zip(free,fresh):
            self.serial += 1
            self.ids[slot] = self.serial
            assigned[slot] = j
        seen = assigned>=0
        self.age[seen] = 0
        self.box[seen] = detections[assigned[seen],:4]
        return assigned,np.where(seen,self.ids,0)


@torch.no_grad()
def extract(model,frames,tracker):
    rgb = frames.cuda().permute(0,3,1,2).flip(1).float()/127.5-1
    delta = (rgb[1::2]-rgb[::2]).mean(1,keepdim=True)
    motion = F.avg_pool2d(torch.cat((delta,delta.abs()),1),20).flatten(1)
    images = rgb[1::2].contiguous()
    with torch.autocast('cuda',dtype=torch.float16):
        levels = list(model.backbone(images).values())
        head = model.head(levels)
    global_x = torch.cat([x.mean((2,3)) for x in levels[:3]]+[motion],1)
    # Decode only COCO person (label 1); retain all classes in the softmax denominator.
    anchors = model.anchor_generator(ImageList(images,[(320,320)]*len(images)),levels)[0]
    scores,idx = head['cls_logits'].float().softmax(-1)[:,:,1].topk(100,dim=1)
    batch = torch.arange(len(images),device='cuda')[:,None].expand_as(idx)
    mask = scores>=.12
    batch,idx,scores = batch[mask],idx[mask],scores[mask]
    boxes = model.box_coder.decode_single(head['bbox_regression'][batch,idx].float(),anchors[idx]).clamp(0,320)
    keep = batched_nms(boxes,scores,batch,.45)
    det = torch.cat((batch[keep,None],boxes[keep],scores[keep,None]),1).cpu().numpy()
    tracks,rois = [],[]
    for k in range(len(images)):
        people = det[det[:,0]==k,1:]
        chosen,ids = tracker.step(people)
        tracks.append(ids)
        for slot in np.flatnonzero(chosen>=0):
            rois.append((k,slot,*people[chosen[slot]]))
    person = torch.zeros(len(images),SLOTS,1157,device='cuda',dtype=torch.float16)
    if rois:
        rows = torch.tensor(rois,device='cuda',dtype=torch.float32)
        coords = rows[:,[0,2,3,4,5]]
        features = [roi_align(h.float(),coords,1,spatial_scale=h.size(-1)/320,sampling_ratio=4,aligned=True).flatten(1) for h in levels[:2]]
        person[rows[:,0].long(),rows[:,1].long()] = torch.cat([*features,rows[:,2:6]/320,rows[:,6:]],1).half()
    return global_x.half().cpu(),person.cpu(),torch.from_numpy(np.stack(tracks)).int()


def prepare(ids):
    CACHE.mkdir(exist_ok=True)
    ids = [v for v in ids if not (CACHE/f'{v}.pt').exists()]
    if not ids:
        return
    model = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT).eval().cuda()
    pending = {}
    done = 0
    for v,start,n,fps,frames in DataLoader(Frames(ids),batch_size=None,num_workers=3,prefetch_factor=1):
        if start==0:
            pending[v] = Tracks(),[]
        tracker,parts = pending[v]
        parts.append(extract(model,frames,tracker))
        if start+len(frames)>=n:
            features,people,tracks = (torch.cat(items) for items in zip(*parts))
            assert len(features)==(n+1)//2 and features.isfinite().all() and people.isfinite().all()
            tmp = CACHE/f'{v}.tmp'
            torch.save((features,people,tracks,2/fps,n/fps),tmp)
            tmp.replace(CACHE/f'{v}.pt')
            del pending[v]
            done += 1
            if done==1 or done%10==0 or done==len(ids):
                print('feature',done,len(ids),v,len(features),tracker.serial,flush=True)
