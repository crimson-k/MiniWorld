"""Causal blind sharpening candidates on predicted 128px crops only."""
from memory_prior import TexturePrior,pool
from copy_detail import combine
from torch.nn import functional as F
import torch

def apply_prior(state,y0,history,net):
    # history: at each query, anchor + three strictly past predictions.
    alpha=state[:,3:4].clamp(0,1)
    band=F.max_pool2d(alpha,5,1,2)
    surface=(.74*alpha+.26*band).clamp(0,1)
    with torch.autocast('cuda',torch.bfloat16):
        guess=net(y0,history)
    amount=(guess-y0)*surface
    return amount

def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    out={k:[]for k in ('MR','ML','same','anchor','motion','strong','surface','combined')}
    for ix in torch.arange(0,len(signals),device=cur.device).split(16):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(16-n)))
        stored=(q[:,None]-ix.new_tensor([[1,2,4]])).clamp_min(0)
        assert (stored<q[:,None]).logical_or(q[:,None]==0).all()
        h=base[stored]
        hs=shape[stored]
        fixed=first.expand(len(q),-1,-1,-1)[:,None]
        x=cur[q]
        frame=base[q]
        other=shape[q]
        no=frame[:,None].expand(-1,3,-1,-1,-1)
        refs=torch.cat((fixed,h),1)
        refs2=torch.cat((fixed,hs),1)
        def prior(x0,past):
            return apply_prior(x,x0,past,net)
        off=prior(frame,frame[:,None].expand(-1,4,-1,-1,-1))
        hold=prior(frame,torch.cat((fixed,no),1))
        z=prior(frame,refs);u=prior(other,refs2)
        avg=.48*frame+.52*other
        for name,pred in zip(out,[frame,other,frame+off,frame+hold,frame+z,frame+1.6*z,other+u,avg+.52*z+.52*u]):
            out[name].append(pred[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in out.items()}
