"""Non-parametric anti-aliasing with a memory of visible edge profiles.
The bank contains contrast, endpoint colors and sharpness, with no image coordinates.
It cannot transplant a patch, alter any object position, or borrow a pose from an asset.
"""
from torch.nn import functional as F
from copy_detail import combine
from surface_lookup import pool
import torch

def read_line(im,mask):
    b,c,h,w=im.shape
    g=F.pad(im,(1,1,1,1),mode='replicate')
    dx=.5*(g[:,:,1:-1,2:]-g[:,:,1:-1,:-2])
    dy=.5*(g[:,:,2:,1:-1]-g[:,:,:-2,1:-1])
    jx,jy,jxy=(pool(k.mean(1,True),3)for k in (dx*dx,dy*dy,dx*dy))
    # Dominant gradient of RGB, oriented dark-to-light for reference retrieval.
    axis=.5*torch.atan2(2*jxy,jx-jy)
    u,v=axis.cos(),axis.sin()
    coherence=((jx-jy).square()+4*jxy.square()).sqrt()/(.00007+jx+jy)
    signed=(u*dx+v*dy).mean(1,True)
    normal=torch.cat((u,v),1)*torch.where(signed<0,-1.,1.)
    r=torch.arange(w,device=im.device)*2/w+1/w-1
    y,x=torch.meshgrid(r,r,indexing='ij')
    ctr=torch.stack((x,y))[None,None]
    offsets=im.new_tensor([-3.8,-2.4,-1.,1.,2.4,3.8])/64.
    coords=ctr+normal[:,None]*offsets[None,:,None,None,None]
    line=F.grid_sample(torch.cat((im,mask),1),coords.permute(0,1,3,4,2).flatten(1,2),
                  padding_mode='border',align_corners=False).unflatten(2,(6,h))
    left=.47*line[:,:,:1,]+.53*line[:,:,1:2]
    right=.47*line[:,:,5:]+.53*line[:,:,4:5]
    low=left[:,:3,0];high=right[:,:3,0]
    edge=high-low
    length=edge.square().mean(1,True).sqrt()
    def proj(delta):return (edge*delta).mean(1,True)/(.00028+length.square())
    alpha=proj(im-low)
    slope=proj(line[:,:3,3]-line[:,:3,2]).clamp(.03,1.08)
    # Curved or crossed edges receive lower confidence.
    cross=((im-low)-alpha*edge).abs().mean(1,True)
    planar=torch.exp(-cross*13.)*coherence
    silhouette=(left[:,3:,0]-right[:,3:,0]).abs()
    active=F.max_pool2d(mask,5,1,2)
    signal=(length/.145).clamp(0,1)*planar*active
    score=signal*(.42+.58*mask)*(.24+slope)*torch.exp(-2.7*(alpha-.50).square())
    key=torch.cat((low,high,silhouette*.23,(length+.025).sqrt(),edge/(length+.12)*.21),1)
    return key,slope,edge,alpha,signal,score

def bank(im,mask):
    key,slope,edge,alpha,signal,score=read_line(im,mask)
    quality,idx=score.flatten(2).topk(128)
    pick=lambda z:z.flatten(2).gather(2,idx.expand(-1,z.shape[1],-1)).transpose(1,2)
    q=quality.transpose(1,2)
    return torch.cat((pick(key),pick(slope),q),2)

def retrieve(query,templates):
    key,slope,edge,alpha,signal,score=query
    b=key.shape[0]
    k=templates[:,:,:-2]
    q=key.flatten(2).transpose(1,2)
    conf=templates[:,:,-1].clamp_min(.0001)
    strength=templates[:,:,-2]
    # kNN in edge-color space. No per-task or per-video codebook.
    def lookup(q):
        dist=(q.square().sum(2,True)+k.square().sum(2)[:,None]-2*q@k.transpose(1,2)).clamp_min(0.)
        logits=-dist*24.+1.2*conf.log()[:,None]
        sims=logits.softmax(-1)
        z=torch.stack((strength,conf),2)
        stats=sims@z
        fit=(sims*dist).sum(2,True)
        return torch.cat((stats,fit),2)
    summary=torch.cat([lookup(piece)for piece in q.split(2048,1)],1).transpose(1,2).reshape(b,3,128,128)
    target,confidence,gap=summary.split(1,1)
    sure=(confidence/.35).clamp(0,1)*torch.exp(-gap*3.)
    return target,sure

def sharpen(query,reference,boost=1.,uniform=False):
    key,slope,edge,a,signal,score=query
    target,sure=reference
    goal=torch.ones_like(target)*.78 if uniform else .77*target+.23*.76
    trust=torch.ones_like(sure)*.7 if uniform else .25+.75*sure
    gain=((goal+.04)/(slope+.04)-.92).clamp(0,1.7)*boost
    ratio=1.+gain
    inside=a.clamp(.001,.999)
    improved=torch.sigmoid(torch.logit(inside)*ratio)
    movable=(a>=0)&(a<=1)
    # An odd, monotonic contraction around the transition midpoint, no ringing.
    delta=signal*trust*edge*(improved-inside)*movable.float()
    return delta

def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    prior=combine(cur,base,signals[:,9:12],'contour')
    out={k:[] for k in ('MR','ML','first','history','hard','split','plain','memory','source')}
    initial=bank(first,cur[:1,3:4])
    existing=torch.cat([bank(base[ix],cur[ix,3:4])for ix in torch.arange(len(cur),device=cur.device).split(8)])
    for ix in torch.arange(len(cur),device=cur.device).split(4):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(4-n)))
        older=(q[:,None]-q.new_tensor([1,5,12])[None]).clamp_min(0)
        assert (older<q[:,None]).logical_or(q[:,None]==0).all()
        anchor=initial.expand(len(q),-1,-1)
        memory=torch.cat((anchor,existing[older].flatten(1,2)),1)
        a=base[q];e=prior[q];vis=cur[q,3:4]
        old=read_line(a,vis);fresh=read_line(e,vis)
        ref=retrieve(old,memory);ref2=retrieve(fresh,memory)
        anchorref=retrieve(fresh,anchor)
        one=sharpen(fresh,anchorref,1.4)
        d=sharpen(fresh,ref2,1.4)
        more=sharpen(fresh,ref2,2.8)
        strong=sharpen(old,ref,2.8)
        uniform=sharpen(fresh,ref2,1.4,True)
        g=F.max_pool2d(vis,5,1,2)
        values=(a,e,e+one,e+d,e+more,.65*(a+strong)+.35*(e+more),e+uniform,a+strong,
                torch.lerp(a,cur[q,:3],g))
        for name,tensor in zip(out,values):out[name].append(tensor[:n].clamp(0,1))
    return {k:torch.cat(z)for k,z in out.items()}
