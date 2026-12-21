"""Query a differentiable canonical density and colour, fitted only from training observations."""
import torch,math
from torch import nn
from torch.nn import functional as F

def camera(xy,P,R):
    # Camera projection: a point p in the object frame has camera location R p + P.
    ray=torch.cat([(xy-xy.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(xy[...,:1])],-1)
    return -(P[:,None]@R)[:,0],(ray[:,None]@R)[:,0]

def volume(field,bounds,x0,ray,nsamp=80,training=False):
    # One differentiable emission-absorption integral for each ray.
    lo,hi=bounds
    size=(hi-lo).clamp_min(1.e-5)
    near=(lo-x0)/(ray+1.e-10);far=(hi-x0)/(ray+1.e-10)
    start=torch.minimum(near,far).amax(-1,True).clamp_min(.04)
    end=torch.maximum(near,far).amin(-1,True)
    gap=(end-start).clamp_min(0.)
    start=torch.where(gap>0,start,torch.zeros_like(start))
    t=(torch.arange(nsamp,device=field.device)[None,:]+(torch.rand_like(gap)if training else .5))/nsamp
    z=start+gap*t
    local=x0[:,None]+ray[:,None]*z[...,None]
    q=2.*(local-lo)/size-1.
    p=F.grid_sample(field[None],q[None,None],align_corners=True,padding_mode='border')[0,:,0].permute(1,2,0)
    flux=F.softplus(p[...,0])*(gap/(.0025*nsamp))
    trans=torch.exp(-torch.cumsum(flux,1))
    coeff=F.pad(trans[:,:-1],(1,0),value=1.)-trans
    rgb=(coeff[...,None]*p[...,1:4].sigmoid()).sum(1)
    alpha=1.-trans[:,-1]
    composite_z=(coeff*z).sum(1)
    return rgb,alpha,composite_z,coeff,z,p

def sample_view(field,bounds,P,R,xy,samples=80):
    shape=xy.shape[:-1];N=len(xy);xy=xy.reshape(N,-1,2)
    ray=torch.cat([(xy-xy.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(xy[...,:1])],-1)
    ray=ray@R
    center=-(P[:,None]@R)
    r=ray.reshape(-1,3);v=center.expand_as(ray).reshape(-1,3)
    ys=[]
    for start in range(0,len(r),24576):
        y,a,d,*_=volume(field,bounds,v[start:start+24576],r[start:start+24576],samples,False)
        ys.append(torch.cat([y,a[:,None],d[:,None]],1))
    return torch.cat(ys).view(*shape,5)

