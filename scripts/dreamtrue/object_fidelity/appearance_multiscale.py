"""Hierarchical perceptual loss on independently jittered foreground scales.
Uses a frozen ViT-S only during training; the reporting model is never loaded.
All mask statistics, low-to-high quality error estimates and targets are detached.
"""
from torch.nn import functional as F
import torch,math
def look(x,g,region,raw,side):
    b=len(x)
    def moments(m):
        t=torch.arange(m.shape[1],device=m.device)
        p=m/(m.sum(1,keepdim=True)+.001)
        mu=(p*t).sum(1,keepdim=True)
        d=(p*(t-mu).square()).sum(1,keepdim=True).sqrt()
        return torch.where(m.sum(1,keepdim=True)>32.,mu,torch.full_like(mu,64.)),d
    u,a=moments(region[:,0].sum(1))
    v,c=moments(region[:,0].sum(2))
    vars=(torch.rand(b//2,7,device=x.device)-.5).repeat(2,1)
    side_len=torch.maximum(a,c)*(4.95+vars[:,0:1]*2.55)
    size=side_len.clamp(32.,134.)
    # Small rotations, in-plane shifts and horizontal reflection. Use identical
    # parameters on the adjacent frames and both views of each supervision pair.
    px=(torch.arange(side,device=x.device)+.5)/side-.5
    angle=vars[:,3,None,None]*.19
    ux=px[None,None,:]*(vars[:,4,None,None]*.32+1.)*torch.sign(vars[:,5,None,None])
    vy=px[None,:,None]*(vars[:,6,None,None]*.32+1.)
    i=u[:,:,None]+size[:,:,None]*(angle.cos()*ux-angle.sin()*vy+vars[:,1,None,None]*.18)
    j=v[:,:,None]+size[:,:,None]*(angle.sin()*ux+angle.cos()*vy+vars[:,2,None,None]*.18)
    pos=(torch.stack([i,j],-1)-63.5)/64.
    src=F.grid_sample(torch.cat([x,g,raw],1),pos,mode='bicubic',padding_mode='border',align_corners=False)
    a,b0,c=src.chunk(3,1)
    r=F.grid_sample(region,pos,padding_mode='zeros',align_corners=False)
    return a,b0,r,c

def identity(teacher,obs,target,region,raw,variant,side):
    x,g,fr,base=look(obs,target,region,raw,side)
    var=(torch.rand(len(x)//2,5,1,1,device=x.device)-.5).repeat(2,1,1,1)
    def features(y):
        v=y+.28*var[:,3:4]*(y-F.avg_pool2d(y,3,1,1,count_include_pad=False))
        z=v*(1.+.18*var[:,:3])+.054*var[:,4:]
        z=(z[:,[2,1,0]].clamp(0.,1.)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
        h=teacher.prepare_tokens_with_masks(z)
        guides=[];scene=[]
        for i,block in enumerate(teacher.blocks):
            h=block(h)
            if i in(2,5,8,11):
                maps=teacher.norm(h)
                guides.append(F.normalize(maps[:,1:].float(),dim=-1))
                scene.append(F.normalize(maps[:,0].float(),dim=-1))
        return torch.stack(guides,1),torch.stack(scene,1)
    with torch.no_grad():
        r,u=features(g)
        if variant!='flat':
            q,s=features(base)
            gap=((q-r).square().sum(-1)+.02).sqrt()
            # More attention where structure was lost. Limit weight assigned
            # to a completely missing region to protect against hallucination.
            weight=(gap/gap.mean((0,2),keepdim=True).clamp_min(.08)).clamp(.42,1.86)
        else:weight=1.
    p,v=features(x)
    w=(.34+F.avg_pool2d(fr,14,14).flatten(1)[:,None])*weight
    patch=((r-p).square().sum(-1)*w).mean()/w.mean()
    word=(u-v).square().sum(-1).mean()
    # Match annotated *change*, not the output's absolute temporal smoothness.
    d0,d1=(p-r).chunk(2)
    s0,s1=(v-u).chunk(2)
    wt=torch.maximum(*w.chunk(2))
    temp=((d0-d1).square().sum(-1)*wt).mean()/wt.mean()
    change=(s0-s1).square().sum(-1).mean()
    return patch,temp,word,change

