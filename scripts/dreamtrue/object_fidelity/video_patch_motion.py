"""Causal 30 Hz detail transport. Reference, robot and object use separate motion models.
No target motion, mask, asset identifier or task enters the rendering graph.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from temporal_material import relative
def cat(*z):return torch.cat(z,1)
def smooth(z,k):return F.avg_pool2d(z,k,1,k//2,count_include_pad=False)
def sharp(z):return z-smooth(z,3)
def gridread(x,uv):
    return F.grid_sample(x.float(),(uv-63.5)/64.,align_corners=False,mode='bilinear',padding_mode='zeros')
def high(z):
    return cat(sharp(z)*7.,(smooth(z,3)-smooth(z,7))*4.)
class LocalDecoder(nn.Module):
    """Initialize motion with an analytical projection. Update correspondences from the current view."""
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.stamps=(0,) if mode=='mono' else (0,1,4,12)
        t=torch.arange(128)
        self.register_buffer('px',torch.stack(torch.broadcast_tensors(t[None],t[:,None]),2).float())
        # Data, source, source detail, predicted detail, location and delta.
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(27+5+6+6+2+3),72,1),stage(72,2))
        self.match=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(3+3+5+5+2+2),48,1),stage(48,1),conv(48,64,3,2),stage(64,1),nn.Conv2d(64,5*16,3,padding=1),nn.PixelShuffle(4))
        self.blend=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(5+6+3+1),48,1),stage(48,1))
        self.read=nn.Sequential(conv(72+48,80,1),stage(80,2))
        self.refine=nn.Sequential(conv(80,128,3,2),stage(128,2),conv(128,144,3,2),stage(144,1),nn.Conv2d(144,64*16,3,padding=1),nn.PixelShuffle(4))
        self.shader=nn.Sequential(conv(144,96,1),stage(96,2),nn.Conv2d(96,15*4,3,padding=1),nn.PixelShuffle(2))
        for head in (self.match,self.shader):
            head[-2].weight.data.mul_(.04)
            head[-2].bias.data.zero_()
    @torch.no_grad()
    def transfer(self,x,pose,origin,tf):
        b,t=x.shape[:2]
        points=origin[:,0,None,None]+self.px
        other=origin[:,1:]
        f=x[:,0,8:16]
        seg=x[:,0,3:4]
        obj_score=seg.permute(0,2,3,1)
        alpha=f[:,3:4].permute(0,2,3,1)
        id0=(f[:,6]*255./12.).round().clamp_(0,19).long()
        n=torch.arange(b,device=x.device)[:,None,None]
        z=(f[:,4]+f[:,5]*256.)*(255./32768.)
        ray=cat(((points-points.new_tensor([159.5,119.5]))/358.64218).permute(0,3,1,2),torch.ones_like(seg)).permute(0,2,3,1)
        k=pose[:,0,2,None,None,None].clamp(.18,1.7)
        def move(pt,mu):
            v=(mu[...,:3]@pt[...,None])[...,0]+mu[...,3]
            return (v[...,:2]/v[...,2:].clamp_min(.1)-ray[...,:2])*358.64218
        positions=[]
        for j in range(1,t):
            a,r=relative(tf[:,0],tf[:,j],pose[:,0],pose[:,j])
            arm=move(z[...,None]*ray,a[n,id0])
            part=move(k*ray,r[:,None,None])
            shift=part*obj_score+arm*alpha*(1.-obj_score)
            obj=points+part-other[:,j-1,None,None]
            total=points+shift-other[:,j-1,None,None]
            positions.append(torch.stack([total,obj],-2))
        return torch.stack(positions,1)
    def history(self,x,pose,origin,tf,src):
        b,t=x.shape[:2]
        if t==1:
            return x.new_zeros((b,48,64,64)),x[:,0,:3]
        z=x[:,1:,:5].flatten(0,1)
        now=x[:,0,:5].repeat_interleave(t-1,0)
        grid=self.transfer(x,pose,origin,tf).flatten(0,1)
        u,v=grid.unbind(-2)
        recent=gridread(z,u)
        subject=gridread(z,v)
        stack=cat(now[:,:3],now[:,:3]-recent[:,:3],recent,subject,now[:,3:],(u-v).permute(0,3,1,2).clamp(-12.,12.)/12.)
        h=self.match(stack).float()
        delta=h[:,:4].tanh()*3.6
        s=gridread(z,u+delta[:,:2].permute(0,2,3,1))
        p=gridread(z,v+delta[:,2:].permute(0,2,3,1))
        y=torch.lerp(s,p,now[:,3:4])
        diff=(y[:,:3]-now[:,:3])
        far=smooth(diff.abs().mean(1,True),5)
        pick=(h[:,4:5]-5.*far).unflatten(0,(b,t-1)).softmax(1)
        signal=cat(y,high(y[:,:3]),diff,far)
        val=self.blend(signal).float().unflatten(0,(b,t-1))
        prior=(pick*y[:,:3].unflatten(0,(b,t-1))).sum(1)
        return (val*F.avg_pool2d(pick.flatten(0,1),2,2).unflatten(0,(b,t-1))).sum(1),prior
    def forward(self,x,uv,ref,origin,pose,top,tf):
        now=x[:,0]
        y=now[:,:3];mask=now[:,3:5]
        sample=F.grid_sample(ref,(uv-63.5)/64.,mode='bicubic',align_corners=False).clamp(0.,1.)
        source=sample[:,:3]
        h=self.stem(cat(now,sample,high(source),high(y),self.px.permute(2,0,1)[None].expand(len(x),-1,-1,-1)/64.-1.,source-y))
        with torch.autocast("cuda",enabled=False):
            # Geometry is accumulated in float to avoid quantizing the camera ray.
            memory,prev=self.history(x,pose,origin,tf,source)
        z=self.read(cat(h,memory))
        v=self.shader(cat(z,self.refine(z))).float()
        gate=(F.max_pool2d(mask[:,1:],15,1,7)+.68*F.max_pool2d(now[:,11:12],7,1,3)).clamp(0.,1.)
        taper=(1.-(self.px-63.5).abs().amax(-1)/64.).mul(5.).clamp_(0.,1.)
        w=gate*taper[None,None]
        link=sample[:,3:4]*now[:,3:4]*now[:,19:20]
        detail=v[:,3:6].tanh()*sharp(y)+v[:,6:9].tanh()*sharp(source)*link
        diff=v[:,9:12].tanh()*(y-prev).clamp(-.16,.16)
        g=v[:,12:15].tanh()*(source-y).clamp(-.24,.24)*link
        rgb=y+w*(.064*v[:,:3]+.75*detail+.35*diff+.45*g)
        return rgb

