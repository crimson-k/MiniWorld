"""Causal texture memory. A registered patch is copied only onto the visible surface.
No future frames, actor metadata, external template, optical pose, or scored image is read.
"""
import torch
from torch.nn import functional as F
from recall import blur,grey,warp_pairs,grid,sample,shrink,morph

def channel_luma(x):
    return grey(x)
def scale(v,k):
    return F.avg_pool2d(v,k,1,k//2,count_include_pad=False)
def block(v,n):
    return F.avg_pool2d(v,n,n)

def registration(now,ref):
    """Small image-space correction within a visible surface. No extrapolation through a gripper."""
    n=len(now)
    x=torch.cat((grey(now[:,:3]),now[:,4:5]*.16),1)
    y=torch.cat((grey(ref[:,:3]),ref[:,4:5]*.16),1)
    # Linearize an already registered patch. Accumulate two robust shifts at 7px and 13px.
    g=grid(128,x.device)
    grid0=g.expand(n,-1,-1,-1)
    disp=torch.zeros_like(grid0)
    for k in (13,9,7):
        p=grid0+disp/64.
        z=sample(y,p)
        support=now[:,3:4]*sample(ref[:,3:4],p)
        gx=F.pad((z[:,:,:,2:]-z[:,:,:,:-2])*.5,(1,1,0,0))
        gy=F.pad((z[:,:,2:]-z[:,:,:-2])*.5,(0,0,1,1))
        d=x-z
        w=support/(1+(d/.13).square())
        prod=torch.cat([((a*b)*w).sum(1,True) for a,b in ((gx,gx),(gx,gy),(gy,gy),(gx,d),(gy,d))],1)
        a,b,c,e,f=scale(prod,k).chunk(5,1)
        a=a+.00045
        c=c+.00045
        denom=(a*c-b*b).clamp_min(1e-7)
        move=torch.cat((c*e-b*f,a*f-b*e),1)/denom
        inc=scale(move.clamp(-1.2,1.2),5).permute(0,2,3,1)
        disp=(disp+.78*inc).clamp(-2.1,2.1)
    p=grid0+disp/64.
    return torch.cat((sample(ref[:,:3],p,'bicubic').clamp(0,1),sample(ref[:,3:5],p)),1)

def layers(x,refs,refine=True):
    n,r=refs.shape[:2]
    if refine:
        obs=x[:,None].expand(-1,r,-1,-1,-1).flatten(0,1)
        refs=registration(obs,refs.flatten(0,1)).unflatten(0,(n,r))
    curr=x[:,:3]
    support=x[:,3:4]
    # Inner material excludes uncertain boundary pixels. The border keeps native appearance.
    valid=support[:,None]*refs[:,:,3:4]
    a=refs[:,:,:3]
    avg=lambda z,k:scale(z.flatten(0,1),k).unflatten(0,(n,r))
    delta=a-curr[:,None]
    agree=delta.abs().mean(2,True)
    den=avg(valid,9).clamp_min(.05)
    error=avg(agree*valid,9)/den
    local=(avg(valid*delta,13)/avg(valid,13).clamp_min(.1)).clamp(-.18,.18)
    same=1-((refs[:,:,4:5]-x[:,None,4:5]).abs().sum((3,4),True)/((refs[:,:,4:5]+x[:,None,4:5]).sum((3,4),True)+.001))
    support_error=(valid*agree).sum((3,4),True)/(valid.sum((3,4),True)+3)
    # Recover lighting from current pixels rather than relighting the entire object with the anchor.
    lo=avg(a,7)
    ref_band=a-lo
    now_band=curr-scale(curr,7)
    low=lo-scale(curr,7)[:,None]-.64*local
    mean=lambda d:avg(d.abs().mean(2,True)*valid,9)/den
    power=mean(ref_band)
    energy=mean(now_band[:,None])
    detail_prize=((power+.018)/(energy+.018)).clamp(.53,1.85)
    agreement=torch.exp(-6*error-2*support_error-1.4*(1.-same))
    valid2=valid*avg(valid,3).sqrt()
    trusted=(.42+1.3*agreement).clamp(0,1)*valid2
    trusted*=((same-.3)*2.5).clamp(0,1)
    # Quality comparison suppresses stale observations, favoring the first view if equally sharp.
    pref=curr.new_tensor([1.95,1.,1.1,1.3]).view(1,4,1,1,1)
    priority=agreement*detail_prize.square()*pref*valid2
    priority*=((same-.4)*2.8).clamp(0,1)
    return low,ref_band-now_band[:,None],trusted,priority

def fuse(x,base,pack,mode):
    low,band,use,priority=pack
    curr=x[:,:3]
    visible=x[:,3:4].clamp(0,1)
    full=scale(morph(visible,9),5)
    if mode=='control':return base
    if mode in ('anchor','plain'):priority=priority[:,:1];use=use[:,:1];band=band[:,:1];low=low[:,:1]
    score=priority.pow(2.2)
    coeff=score/score.sum(1,True).clamp_min(.001)*use
    if mode=='plain':coeff=torch.zeros_like(coeff)
    safe=torch.exp(-5.5*scale((curr-base).abs().mean(1,True),5))
    # Refuse to smear the outline when the low-frequency decoder proposes a different shape.
    raw=base+full*(curr-base)*(1.-.70*safe)
    strong=mode=='strong'
    transferred=((band*(1.02 if strong else .85)+low*(.83 if strong else .51))*coeff).sum(1)
    contrast=(.26 if strong else .14)
    detail=curr-scale(curr,3)
    edge=(curr-base)-scale(curr-base,3)
    raw=raw+transferred+full*edge*safe*.42+visible*detail*contrast
    # No write beyond the estimated object's neighborhood.
    return raw.clamp(0,1)
