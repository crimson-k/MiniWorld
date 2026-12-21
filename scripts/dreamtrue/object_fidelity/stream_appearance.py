"""Standalone causal memory for the MiniWorld C stream, without dataset, statistics or label readers.

    engine = VideoAppearance(weights_dir)
    engine.begin(observed_first_bgr)
    frames = engine.push(forecast_bgr, command_render)

The image types are uint8 BGR [H,W,3] or [T,H,W,3] in OpenCV's channel order.
command_render must be the four channels of the same command-only FK renderer in its native order.
The first push includes frame zero. Reset with begin() at the start of every episode.
The default output is M before video encoding. Call with stages=True to also inspect MR and ML.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from motion_memory import ShortMemory
from fine_memory import FineMemory
from surface_reader import SurfaceReader
from recall import blur,shrink,morph,select_bank,warp_pairs
from visible_atlas import axis,register,assess,fill

SIDE=128
def box(prob,side=SIDE):
    # Center using the model's own estimate of the entire object. Do not extrapolate outside frame.
    weight=prob[:,1].float().pow(2)
    x=weight.sum(1)
    y=weight.sum(2)
    px=(x*torch.arange(x.shape[1],device=x.device)).sum(1)/x.sum(1).clamp_min(1)
    py=(y*torch.arange(y.shape[1],device=y.device)).sum(1)/y.sum(1).clamp_min(1)
    left=(px-side/2).round().clamp(0,320-side)
    top=(py-side/2).round().clamp(0,240-side)
    return torch.stack([left,top],-1).long()

def indices(boxes,side=SIDE):
    d=torch.arange(side,device=boxes.device)
    row=boxes[:,1,None,None]+d[None,:,None]
    col=boxes[:,0,None,None]+d[None,None,:]
    return (torch.arange(len(boxes),device=boxes.device)[:,None,None],row,col)


def known(first,cur,arm,model):
    merged=torch.cat((first,cur))
    arms=torch.cat((arm[:1],arm))
    out=[]
    for i in torch.arange(len(merged),device=cur.device).split(16):
        n=len(i)
        i=torch.cat((i,i[-1:].expand(16-n)))
        with torch.autocast('cuda',torch.bfloat16):
            logits=model(merged[i],first.expand(len(i),-1,-1,-1),arms[i])
        out.append(logits[:n].float().sigmoid())
    m=torch.cat(out)
    rect=box(m)
    crop=torch.cat((merged,m,arms[:,3:4]),1).permute(0,2,3,1)[indices(rect)].permute(0,3,1,2)
    return crop,rect


def combine(now,base,pred,variant):
    # The target alignment is never used here. Retrieve a low-frequency correction and/or
    # sharp material from the current model's own reference branch.
    foreground=now[:,3:4]
    shape=now[:,4:5]
    edge=(morph(shape,9)-shrink(shape,9)).clamp(0,1)
    raw=now[:,:3]
    strength=(foreground*1.25).clamp(0,1)
    mismatch=blur((base-raw).abs().mean(1,True),7)
    relief=(raw-base)*(.18+.72*(1-torch.exp(-11*mismatch)))*edge
    field=base+relief
    diff=pred-field
    low=blur(diff,5)
    if variant.startswith("detail"):
        gain=.56
    elif variant.startswith("contour"):
        gain=.41
    else:gain=.93
    edge_gain=.19 if variant.startswith('detail') else .10
    sharp=pred-blur(pred,3)
    pressure=(strength+.15*edge).clamp(0,1)
    x=field+pressure*((1.03*diff+(gain-1.03)*low)+edge_gain*sharp)
    return x.clamp(0,1)

class VideoAppearance:
    def __init__(self, weights_dir):
        p=Path(weights_dir)
        evidence=json.loads((p/'appearance_locked.json').read_text())
        assert evidence['experiment']=='appearance'
        def load(name,model):
            path=p/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=evidence['models'][name]:
                raise ValueError('Weights do not match the locked evaluation: '+name)
            info=torch.load(path,map_location='cpu',weights_only=True)
            model.load_state_dict(info['net'])
            return model.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
        self.field=load('motion_short_s4.pt',ShortMemory('short'))
        self.body=load('reproject_edge.pt',FineMemory())
        self.detector=load('silhouette.pt',SurfaceReader())
        self.first=None

    @staticmethod
    def _convert(array,width):
        x=torch.as_tensor(array,device='cuda')
        if x.ndim==3:x=x[None]
        if x.dtype!=torch.uint8 or x.shape[1:]!=(240,320,width):
            raise ValueError('Expected one or more uint8 240x320 images with '+str(width)+' channels.')
        return x.permute(0,3,1,2).float()/255.

    @torch.inference_mode()
    def begin(self,first):
        x=self._convert(first,3)
        if len(x)!=1:raise ValueError('Use exactly one observed frame per episode.')
        self.first=x
        self.crops=None
        self.history=None
        self.next=0

    @torch.inference_mode()
    def _emit(self,cur,arm):
        if self.crops is None:
            local,box_now=known(self.first,cur,arm,self.detector)
            self.crops=local
            self.history=cur[:1].clone()
            box_now=box_now[1:]
        else:
            local,box_now=known(self.first,cur,arm,self.detector)
            self.crops=torch.cat([self.crops,local[1:]])
            box_now=box_now[1:]
        crop=self.crops
        keys=select_bank(crop,1)
        axes=axis(crop)
        t0=self.next
        t1=t0+len(cur)
        history=torch.cat((self.history,cur))
        assert len(crop)==t1+1
        out={k:cur.clone().permute(0,2,3,1) for k in ('M','MR','ML')}
        # The original camera head estimates one image per query, with three strictly earlier RGB slots.
        # The deployed 4,000/3,000-step readout uses -1, -4, -16, overriding the pretraining defaults.
        for ix in torch.arange(int(t0==0),len(cur),device=cur.device).split(16):
            n=len(ix)
            if not n:continue
            j=torch.cat([ix,ix[-1:].expand(16-n)])
            q=j+t0
            ids=(j[:,None]+len(self.history)+j.new_tensor([-1,-4,-16])[None,:]).clamp_min(0)
            assert bool((ids<j[:,None]+len(self.history)).all())
            assert bool((keys[q]<=q[:,None]).all())
            with torch.autocast('cuda',torch.bfloat16):
                frame=self.field(cur[j],self.first.expand(len(j),-1,-1,-1),arm[j],history[ids],'all')[0]
            frame=frame.clamp(0,1)
            x=crop[q+1]
            refs=crop[keys[q]]
            raw=x[:,None].expand_as(refs).flatten(0,1)
            aligned=warp_pairs(raw,refs.flatten(0,1)).unflatten(0,(len(q),4))
            with torch.autocast('cuda',torch.bfloat16):
                detail=self.body(x,aligned,'all')[0]
            shape=register(axes,(q+1)[:,None].expand_as(keys[q]),keys[q],refs,x)
            quality=assess(x,shape,True)
            idx=indices(box_now[j])
            predicted=frame.permute(0,2,3,1)
            texture=combine(x,predicted[idx].permute(0,3,1,2),detail,'contour')
            material=fill(x,texture,quality,'atlas_focusink')
            for tag,z in out.items():
                z[ix]=predicted[:n]
                if tag!='MR':
                    replacement=texture if tag=='ML'else material
                    z[ix[:,None,None],idx[1][:n],idx[2][:n]]=replacement[:n].permute(0,2,3,1)
        self.next=t1
        self.history=history[-min(16,t1):].clone()
        return out

    @torch.inference_mode()
    def push(self,forecast,command_render,stages=False):
        if self.first is None:raise RuntimeError('Call begin(first) before push.')
        x,fk=self._convert(forecast,3),self._convert(command_render,4)
        if not len(x) or len(x)!=len(fk):
            raise ValueError('The emitted frames and FK command frames must have the same positive length.')
        # The first frame is preserved unchanged. No later, ungenerated frame is required.
        out=self._emit(x,fk)
        def uint(z):
            if not bool(torch.isfinite(z).all()):raise ValueError('Non-finite appearance')
            return (255*z).round().byte().cpu().numpy()
        return {k:uint(v)for k,v in out.items()} if stages else uint(out['M'])
