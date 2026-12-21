"""Causal motion-conditioned detail generation. No critic or labels at inference."""
from motion_surface import MotionSurface,pool,torch,F
from copy_detail import combine

def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    out={k:[]for k in ('MR','ML','static','pair','sharp','counter','edge','ink','blend')}
    prior=torch.cat((base,cur[:,3:4]),1)
    prior[0,:3]=first[0]
    for ix in torch.arange(0,len(signals),device=cur.device).split(12):
        n=len(ix)
        q=torch.cat((ix,ix[-1:].expand(12-n)))
        slots=torch.stack((torch.zeros_like(q),(q-1).clamp_min(0),(q-6).clamp_min(0)),1)
        assert ((slots<q[:,None])|(q[:,None]==0)).all()
        x=signals[q,:9]
        refs=prior[slots]
        with torch.autocast('cuda',torch.bfloat16):
            paint,flow,detail,color=net(x,refs)
            static=net(x,refs[:,:1].expand_as(refs))[0]
        a=base[q];b=shape[q]
        cloth=paint-a
        high=cloth-pool(cloth,5)
        candidates=(a,b,static,paint,a+1.52*cloth,paint-color,b+high,b+cloth,.6*paint+.4*b)
        for k,u in zip(out,candidates):out[k].append(u[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in out.items()}
