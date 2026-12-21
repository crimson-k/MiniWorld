"""Per-pixel material reconstruction from stored temporal phases, no ground-truth motion."""
from phase_memory import PacketReader,pool
from copy_detail import combine
from torch.nn import functional as F
import torch

def score_inputs(signals,first,net,packet):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    out={k:[]for k in ('MR','ML','native','single','first','active','detail','lift','strong','accent')}
    for ix in torch.arange(0,len(signals),device=cur.device).split(12):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(12-n)))
        stored=(q[:,None]-q.new_tensor([1,5])[None]).clamp_min(0)
        assert (stored<q[:,None]).logical_or(q[:,None]==0).all()
        x=packet[q]
        raw=x[:,-1]
        a=base[q]
        prior=shape[q]
        seen=cur[q,3:4]
        h=packet[stored,-1]
        fst=first.expand(len(x),-1,-1,-1)
        def project(recent,kind):
            refs=torch.cat((fst[:,None],recent),1)
            with torch.autocast('cuda',torch.bfloat16):views=net(x,refs,kind)
            paint,high,vis,conf=views
            return paint-raw,high,vis.sigmoid(),conf.sigmoid()
        allframes=project(h,'memory')
        anchor=project(fst[:,None].expand_as(h),'memory')[0]
        once=project(fst[:,None].expand_as(h),'single')[0]
        d,band,v,t=allframes
        alpha=F.max_pool2d(seen,5,1,2)*(.53+.47*v)
        active=alpha*(.52+.65*t)
        # Same crop and calibrated mean chroma as MR. Edges can also be read independently.
        edge=d-pool(d,5)
        low=pool(d,7)
        mixed=prior*(1-alpha)+a*alpha
        variants=(a,prior,a+active*(raw-a),a+active*once,a+active*anchor,a+active*d,
                  prior+active*edge,a+active*(d-.84*low),a+1.85*active*edge,
                  prior+1.33*active*band)
        for k,u in zip(out,variants):out[k].append(u[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in out.items()}
