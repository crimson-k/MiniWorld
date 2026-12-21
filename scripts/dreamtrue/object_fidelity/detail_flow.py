"""Appearance-only flow. Inference receives frozen per-frame visual features and past images.
Motion conditions, initial visibility and all regional estimates come from already emitted pixels.
"""
from appearance_residual import ResidualFlow
from visual_volume import VolumeMemory
from surface_lookup import pool
from read_feature_volume import project
from copy_detail import combine
from torch.nn import functional as F
import torch

SIGMA=.075

def context(model,state,first,history):
    frame=state[:,6:9]
    body,appearance,texture,vis,full=project(model,frame,first,history)
    return frame,appearance,state[:,:3],state[:,3:4],state[:,4:5],vis

def draw(model,views,iterations,kind='clean'):
    frame,paint,raw,vis,body,confidence=views
    if kind=='clean':initial=torch.zeros_like(frame)
    elif kind=='source':
        signal=paint-raw;initial=((signal-pool(signal,5))/.053).clamp(-2,2)*.55
    elif kind=='detail':
        initial=((frame-pool(frame,3))/.065).clamp(-2,2)*.35
    else:raise KeyError(kind)
    z=initial
    for j in range(iterations):
        time=frame.new_full((len(frame),1,1,1),j/iterations)
        with torch.autocast('cuda',torch.bfloat16):v=model(views,z,time)
        z=z+v/iterations
    alpha=(.71*vis+.29*confidence)*(.7+.3*body)
    signal=SIGMA*z.clamp(-4,4)
    return (frame+alpha*signal).clamp(0,1)
def score_inputs(signals,first,net):
    flow,volume=net
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    outs={k:[]for k in ('MR','ML','anchor','motion','source','detail','once','hybrid')}
    for ix in torch.arange(0,len(signals),device=cur.device).split(12):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(12-n)))
        j=(q[:,None]-q.new_tensor([1,7])[None]).clamp_min(0)
        assert (j<q[:,None]).logical_or(q[:,None]==0).all()
        anchor=first.expand(len(q),-1,-1,-1)
        refs=base[j]
        c=context(volume,signals[q],anchor,refs)
        static=context(volume,signals[q],anchor,anchor[:,None].expand_as(refs))
        hold=draw(flow,static,4)
        motion=draw(flow,c,4)
        src=draw(flow,c,4,'source')
        soft=draw(flow,c,4,'detail')
        once=draw(flow,c,1)
        delta=motion-base[q]
        blend=shape[q]+.72*delta-.18*pool(delta,5)
        for k,t in zip(outs,(base[q],shape[q],hold,motion,src,soft,once,blend)):
            outs[k].append(t[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in outs.items()}
