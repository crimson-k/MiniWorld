"""Prepare shape-tolerant appearance targets for a loss. Do not import from inference."""
from pathlib import Path as P
import torch
import torch.nn.functional as F
from surface_points import SurfaceLookup,settle,ramp,grid,look,pool
from reproject_motion import align_target

def teacher_model(path):
    net=SurfaceLookup().to('cuda',memory_format=torch.channels_last)
    rec=torch.load(path,weights_only=True,map_location='cpu')
    net.load_state_dict(rec['net'])
    return net.eval().requires_grad_(False)

@torch.no_grad()
def match(net,current,seen,target,visible):
    """Refine a rigid 2D target fit with a local, bounded correction.
    A low confidence match receives less supervision. The target never conditions generation.
    """
    g=grid(128).to(current.device)
    with torch.autocast('cuda',torch.bfloat16):raw,confidence,_,_=net(current,target)
    t=confidence.sigmoid()
    weight=seen*look(visible,raw)*t[:,:1]*t[:,1:2]
    flow=settle(raw,weight)
    d=raw-flow
    # Use smooth predictions. Do not let large pointwise jitter crumple fine print.
    robust=flow+.44*d.clamp(-.026,.026)
    p=look(target,robust,'bicubic').clamp(0,1)
    v=look(visible,robust)
    q,h,_=align_target(torch.cat((current,seen),1),target,visible)
    e0=(q-current).abs().mean(1,True)
    e1=(p-current).abs().mean(1,True)
    mean=lambda a:(a*seen).sum((2,3),True)/seen.sum((2,3),True).clamp_min(1)
    prefer=mean(e1+.095*(1-v))<mean(e0+.095*(1-h))*.9
    target=torch.where(prefer,p,q)
    agree=torch.where(prefer,v,h)
    gap=pool((current-target).abs().mean(1,True),5)
    fit=torch.exp(-5.5*gap)
    weight=fit*seen*agree
    return target,weight,prefer.flatten(),torch.cat((mean(e0),mean(e1)),1).flatten(1)
