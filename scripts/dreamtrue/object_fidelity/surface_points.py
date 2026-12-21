"""Read sharp local material by predicted pixel correspondences. Does not use motion commands or labels."""
from surface_lookup import SurfaceLookup,grid,look,pool,up
from copy_detail import combine
from torch.nn import functional as F
import torch

def smooth(x,k):
    a=F.avg_pool2d(x,4,4)
    return up(pool(a,k))

def settle(coords,wt):
    # A local affine surface is fitted in image coordinates. It cannot reposition an
    # object or extend the estimated visible region. Its only output is a lookup map.
    w=F.avg_pool2d(wt,4,4)
    p=grid(32).to(coords.device)
    d=F.avg_pool2d(coords,4,4)-p
    def calc(width):
        v=torch.cat((d,p.expand_as(d),d*p,p[:,:1]*d[:,1:],p[:,1:]*d[:,:1],p.square().expand_as(d),(p[:,:1]*p[:,1:]).expand_as(d[:,:1])),1)
        avg=pool(w*v,width)/pool(w,width).clamp_min(.018)
        u,xy,c,cxy,cyx,s,xy2=avg.split((2,2,2,1,1,2,1),1)
        a,b=(s-xy.square()).clamp_min(.00005).split(1,1)
        e=xy2-xy[:,:1]*xy[:,1:]
        ax=c-u*xy
        dx=torch.cat((ax[:,:1],cxy-u[:,1:]*xy[:,:1]),1)
        dy=torch.cat((cyx-u[:,:1]*xy[:,1:],ax[:,1:]),1)
        inv=(a*b-e.square()).clamp_min(.000001).reciprocal()
        da=((b*dx-e*dy)*inv).clamp(-1.7,1.7)
        db=((a*dy-e*dx)*inv).clamp(-1.7,1.7)
        full=grid(128).to(coords.device)-up(xy)
        return up(u)+up(da)*full[:,:1]+up(db)*full[:,1:]
    return grid(128).to(coords.device)+.70*calc(5)+.30*calc(11)

def ramp(u,lo,hi):
    z=((u-lo)/(hi-lo)).clamp(0,1)
    return z*z*(3.-2*z)
def grey(v):
    return (.11*v[:,:1]+.59*v[:,1:2]+.30*v[:,2:3])
def quality(v,crop):
    mask=crop[:,3:4]
    colors=grey(v)
    energy=(colors-pool(colors,5)).abs()*mask
    return energy.sum((1,2,3))/mask.sum((1,2,3)).clamp_min(8.)
def choose(crops,base):
    available=crops[:,3].sum((1,2))
    conf=available/crops[:,4].sum((1,2)).clamp_min(8.)
    power=quality(base,crops)
    seq=torch.arange(len(base),device=base.device)
    age=seq[:,None]-seq[None,:]
    score=.58*conf+.42*torch.tanh(26*power)
    mask=(available>=116)&(conf>.49)
    bank=[torch.zeros_like(seq)]
    for start,end in ((1,2),(3,8),(9,999)):
        valid=mask[None,:]&(age>=start)&(age<=end)
        rank=score[None,:]-.0045*age
        selected=rank.masked_fill(~valid,-2).argmax(1)
        bank.append(torch.where(valid.any(1),selected,0))
    return torch.stack(bank,1)
def maps(net,current,surface,source,refmask,raw=None):
    # Matching runs on source imagery. It receives no crop coordinates or measured pose.
    with torch.autocast('cuda',torch.bfloat16):
        grid0,t,logits,off=net(current,source)
    conf=t[:,0:1].sigmoid()
    occluded=t[:,1:].sigmoid()
    coverage=surface*look(refmask,grid0)*occluded
    weight=coverage*conf
    regular=settle(grid0,weight)
    coords=grid0*.22+regular*.78
    tex=look(source,coords,'bicubic').clamp(0,1)
    support=look(refmask,coords)*surface
    texture=pool((grey(tex)-pool(grey(tex),5)).abs(),7)
    base=pool((grey(current)-pool(grey(current),5)).abs(),7)
    score=ramp(conf,.12,.75)*support
    delta=(tex-current).abs().mean(1,True)
    gap=pool(delta*support,7)/pool(support,7).clamp_min(.1)
    fidelity=torch.exp(-3.6*gap)
    better=((texture+.016)/(base+.016)).clamp(.48,2)
    trust=score*fidelity*better.sqrt()
    return tex,trust,support,conf,gap
def readout(current,surface,source,refmask,net):
    nr=source.shape[1]
    expand=lambda q:q[:,None].expand(-1,nr,-1,-1,-1).flatten(0,1)
    signals=maps(net,expand(current),expand(surface),source.flatten(0,1),refmask.flatten(0,1))
    return [v.unflatten(0,(len(current),nr))for v in signals]

def material(base,parts,kind):
    tex,w,v,conf,gap=parts
    if kind=='first':
        tex,w,v,conf,gap=[t[:,:1]for t in parts]
    if kind=='history':
        tex,w,v,conf,gap=[t[:,1:]for t in parts]
    rank=w.clone()
    if kind!='history':rank[:,0]*=1.32
    rank=pool(rank.flatten(0,1),5).reshape_as(rank)
    mix=rank.pow(6)
    mix=mix/mix.sum(1,True).clamp_min(1.e-7)
    error=tex-base[:,None]
    low=pool(error.flatten(0,1),7).reshape_as(error)
    corrected=(error-.72*low)
    gain=(w*1.90).clamp(0,1)
    if kind=='strong':
        gain=(w*3.25).clamp(0,1)
        corrected=error-.37*low
    if kind=='tame':gain=(w*1.05).clamp(0,1)
    return (base+(mix*gain*corrected).sum(1)).clamp(0,1)

def score_inputs(signals,first,net):
    cur=signals[:,:6]
    base=signals[:,6:9]
    shape=combine(cur,base,signals[:,9:12],'contour')
    bank=choose(cur,base)
    refs=base.clone()
    refs[:1]=first
    out={k:[]for k in ('MR','ML','first','history','motion','strong','tame','hybrid')}
    for ix in torch.arange(0,len(signals),device=cur.device).split(8):
        n=len(ix);q=torch.cat((ix,ix[-1:].expand(8-n)))
        stored=bank[q]
        assert (stored<q[:,None]).logical_or(q[:,None]==0).all()
        x=base[q]
        mask=cur[q,3:4]
        pieces=readout(x,mask,refs[stored],cur[stored][:,:,3:4],net)
        for label in out:
            if label=='MR':y=x
            elif label=='ML':y=shape[q]
            elif label=='hybrid':y=material(shape[q],pieces,'motion')
            else:y=material(x,pieces,label)
            out[label].append(y[:n])
    return {k:torch.cat(v)for k,v in out.items()}
