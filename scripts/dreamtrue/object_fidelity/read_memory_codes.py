"""Only forecast crops and their own history are accepted at inference."""
from visual_memory_codes import MemoryBottleneck
from surface_lookup import pool
from copy_detail import combine
from torch.nn import functional as F
import torch

def project(net,x,first,past):
    refs=torch.cat((first[:,None],past),1)
    with torch.autocast('cuda',torch.bfloat16):views=net(x,refs)
    y,band,alpha,cover,score,gate=views
    return y.clamp(0,1),band,alpha.sigmoid(),score.sigmoid()
def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    out={k:[]for k in ('MR','ML','anchor','memory','surface','relight','etch','full','nohist')}
    for ix in torch.arange(0,len(signals),device=cur.device).split(12):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(12-n)))
        stored=(q[:,None]-q.new_tensor([1,7])[None]).clamp_min(0)
        assert (stored<q[:,None]).logical_or(q[:,None]==0).all()
        x=base[q]
        prior=shape[q]
        g=cur[q]
        seen=g[:,3:4]
        h=base[stored]
        blur=pool(seen,3)
        fst=first.expand(len(x),-1,-1,-1)
        b=project(net,x,fst,h)
        anchor=project(net,x,fst,fst[:,None].expand_as(h))[0]
        paint,bands,vis,confidence=b
        alpha=F.max_pool2d(seen,5,1,2)*vis
        trust=confidence*alpha
        detail=paint-pool(paint,5)
        guide=x-pool(x,5)
        safe=trust*(1.-((pool(paint,7)-pool(x,7)).abs().mean(1,True)*4.).clamp(0,1))
        diff=detail-guide
        variants=(x,prior,torch.lerp(prior,anchor,trust),torch.lerp(prior,paint,trust),
            torch.lerp(x,paint,alpha),x+trust*diff,
            prior+safe*diff,torch.lerp(x,paint,seen),torch.lerp(x,anchor,seen))
        for k,u in zip(out,variants):out[k].append(u[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in out.items()}
