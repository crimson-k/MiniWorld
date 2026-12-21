"""Causal temporal reconstruction in object and robot motion coordinates.
Both optical flow directions come from pairs of PREDICTED frames (t, t-1).
Only supported past detail is admitted; an occlusion must expose the current frame.
"""
from pathlib import Path
import os,sys,torch,types
from torch.nn import functional as F
class Config(types.SimpleNamespace):
    def __contains__(self,k):return hasattr(self,k)
def flow_model():
    base=Path('/data1/fangxuebin/evaluation/WorldArena/video_quality')
    sys.path.insert(0,str(base/'WorldArena'/'third_party'))
    from RAFT.core.raft import RAFT
    net=RAFT(Config(small=False,dropout=0.,alternate_corr=False,mixed_precision=False))
    weights=torch.load(base/'models_downloaded/subject_consistency/raft-things.pth',map_location='cpu',weights_only=True)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()})
    return net.requires_grad_(False).eval().cuda()
def base_grid(x):
    h,w=x.shape[-2:]
    p=(torch.arange(w,device=x.device)+.5)*2/w-1.
    q=(torch.arange(h,device=x.device)+.5)*2/h-1.
    return torch.stack(torch.broadcast_tensors(p[None],q[:,None]),2)[None]
def mean(x,k=3):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def read(x,q,mode='bilinear'):return F.grid_sample(x,q,mode=mode,align_corners=False,padding_mode='border')
def flow_pair(net,new,old):
    pair=torch.cat([new,old],0)[:,[2,1,0]].mul(255.).contiguous()
    rhs=torch.cat(pair.chunk(2)[::-1],0).contiguous()
    inverse,direct=net(pair,rhs,iters=10,test_mode=True)[1].chunk(2)
    g=base_grid(new)
    offset=inverse.permute(0,2,3,1)/new.new_tensor([160.,120.])
    q=g+offset
    quality=(inverse+read(direct,q)).square().sum(1,True)
    allow=.045+.010*inverse.square().sum(1,True)
    gate=(1.+quality/allow).reciprocal()*((1.-q.abs().amax(3)[:,None])*110.).clamp(0.,1.)
    return q,gate
@torch.inference_mode()
def maps(net,x,head):
    past=torch.cat([head,x[:-1]],0)
    q=[];v=[]
    for a,b in zip(x.split(6),past.split(6)):
        flow,validity=flow_pair(net,a,b)
        q.append(flow);v.append(validity)
    return torch.cat(q),torch.cat(v)
def energy(x):
    signal=(x*x.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,True)
    e=signal-mean(signal)
    return (mean(e.square(),7)+.00008).sqrt()
def stable(x,ref,q,occ,kind):
    outputs=[]
    # Reproject and validate previous high-frequency features and diffuse colour individually.
    past=ref
    for im,uv,conf in zip(x.split(1),q.split(1),occ.split(1)):
        sample=read(past,uv,'bicubic').clamp(0.,1.)
        diff=sample-im
        high=im-mean(im,5)
        hist=sample-mean(sample,5)
        dc=diff-(hist-high)
        energy_now=energy(im)
        energy_old=energy(sample)
        snr=energy_old/(energy_now+.0001)
        contrast=((snr-.85)*2.).clamp(0.,1.)
        lum=mean(diff.abs().mean(1,True))
        mass=(1.+(lum/(.022+.45*energy_now)).square()).reciprocal()
        edges=mean((hist-high).abs().mean(1,True))
        agree=(1.+(edges/(energy_now*1.2+.016)).square()).reciprocal()
        keep=mass*agree*conf
        # Clip transported RGB to a local colour envelope; an edge appearing now cannot be suppressed.
        lo=-F.max_pool2d(-im,3,1,1)-.007
        hi=F.max_pool2d(im,3,1,1)+.007
        if kind=='temporal':
            candidate=im+keep*(.72*dc+(.18+.54*contrast)*(hist-high))
        elif kind=='edge':
            candidate=im+keep*(.22*dc+contrast*.80*(hist-high))
        else:raise ValueError(kind)
        current=torch.minimum(hi,torch.maximum(lo,candidate)).clamp(0.,1.)
        outputs.append(current)
        past=current
    return torch.cat(outputs)

