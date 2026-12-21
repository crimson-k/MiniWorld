"""Read an object-conditioned feature volume on the current visible material.
No new labels, time index, task token or category enter the appearance decoder.
"""
from visual_volume import VolumeMemory
from surface_lookup import pool
from copy_detail import combine
from torch.nn import functional as F
import torch

def project(net,x,first,past):
    refs=torch.cat((first[:,None],past),1)
    with torch.autocast('cuda',torch.bfloat16):views=net(x,refs)
    body,paint,draft,alpha,cover,score,_,_,query=views
    return body,paint,draft,alpha.sigmoid(),cover.sigmoid()

def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    out={k:[]for k in ('MR','ML','anchor','motion','surface','body','raw','hybrid','color','relief')}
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
        painter,paint,draft,vis,whole=b
        alpha=(.63*seen+.37*blur)*(.36+.64*vis)
        support=vis*(.42*seen+.58*F.max_pool2d(seen,7,1,3))
        diff=paint-x
        slow=pool(diff,5)
        xyz=x+support*(diff-.78*slow)
        variants=(x,prior,torch.lerp(x,anchor,alpha),torch.lerp(x,painter,alpha),
                  torch.lerp(x,paint,support),torch.lerp(x,draft,alpha),
                  torch.lerp(x,paint,seen),torch.lerp(prior,paint,.57*support),
                  xyz,torch.lerp(xyz,prior,.42))
        for k,u in zip(out,variants):out[k].append(u[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in out.items()}
