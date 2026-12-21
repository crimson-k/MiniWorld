"""Causal motion-compensated feature decoding of a rendered MiniWorld rollout.
Robot motion uses FK of commands corrected by a causal model, object motion comes from a separate 
command-only predictor. History collects generated RGB, never previous GT.
"""
import torch
from torch import nn
import torch.nn.functional as F
from fine_arm import FineArm
from net import conv,stage
from causal_surface import stack
from common import E

def tensor_transforms(x):
    T=x.new_tensor(E)
    return torch.cat([T[:,:3]@x[:,:,:,:3],T[:,:3]@x[:,:,:,3:]+T[:,3:]],-1)
def rigid(x,y):
    r=y[...,:3]@x[...,:3].transpose(-1,-2)
    p=y[...,3:]-(r@x[...,3:])
    return torch.cat([r,p],-1)
def object_pose(m):
    return torch.cat([m[:,6:15].reshape(-1,3,3),m[:,:3,None]],-1)
def relative(a,prev,m,h):
    b=len(m)
    xr=rigid(tensor_transforms(a.view(b,20,3,4)),tensor_transforms(prev.view(b,20,3,4)))
    xo=rigid(object_pose(m),object_pose(h))
    return xr,xo
class RegisteredViews(FineArm):
    def __init__(self,enabled=True):
        super().__init__()
        self.enabled=enabled
        self.hist0=nn.Sequential(nn.PixelUnshuffle(2),conv(4*24,48,1),stage(48,1),
                                conv(48,64,3,2),stage(64,2),nn.Conv2d(64,4*48,1),nn.PixelShuffle(2))
        self.flow_head=nn.Sequential(nn.Conv2d(48,4*4,3,padding=1),nn.PixelShuffle(2))
        self.readback=nn.Sequential(conv(48*2+4*16,80,1),stage(80,2),nn.Conv2d(80,4*6,1),nn.PixelShuffle(2))
        for head in (self.flow_head,self.readback):
            head[-2].weight.data.mul_(.08)
            nn.init.zeros_(head[-2].bias)
    @torch.no_grad()
    def correspondence(self,raw,pose,trans):
        b=len(raw)
        act,obj=trans
        # Coverage and depth are reconstructed from the supersampled robot cue.
        d=(raw[:,4]+256.*raw[:,5])*(255./32768.)
        idx=(raw[:,6]*255./12.).round().long().clamp(0,19)
        i=torch.arange(b,device=raw.device)[:,None,None]
        rb=act[i,idx]
        obs=self.coords.permute(0,2,3,1)
        uv=self.centre*obs
        direction=torch.cat([uv/358.64218,torch.ones_like(uv[...,:1])],-1)
        def warp(z,T):
            point=z[...,None]*direction
            a=(T[...,:3]@point[...,None])[...,0]+T[...,3]
            return a[...,:2]/a[...,2:].clamp_min(.1)*358.64218/self.centre
        gripper=warp(d,rb)
        target=warp(pose[:,2,None,None],obj[:,None,None])
        if self.enabled:return gripper,target
        return obs.expand(b,-1,-1,-1),obs.expand(b,-1,-1,-1)
    def align(self,raw,pose,trans,past,x,base,visible):
        with torch.autocast('cuda',enabled=False):
            ga,gt=self.correspondence(raw,pose,trans)
            r=raw[:,3:4].permute(0,2,3,1)
            v=visible.permute(0,2,3,1)
            iden=self.coords.permute(0,2,3,1)
            # Source coordinates for transfers. A foreground object can hide a robot link.
            grid=gt*v+(1-v)*(ga*r+(1-r)*iden)
            delta=(grid-iden)*self.centre/25.
            seen=F.grid_sample(past,grid,align_corners=False,padding_mode='border')
            f=stack(seen,x,base,visible,raw[:,3:4],delta.permute(0,3,1,2).clamp(-2,2),
                    3*(seen[:,:3]-base),4*(x-seen[:,:3]),raw[:,7:8])
        h=self.hist0(f)
        q=self.flow_head(h).float()
        with torch.autocast('cuda',enabled=False):
            adjust=grid+q[:,:2].permute(0,2,3,1).tanh()*6./self.centre
            color=F.grid_sample(past[:,:3],adjust,align_corners=False,padding_mode='border')
        return h,color,q[:,2:]
    def forward(self,x,first,cmd,prev,p0,pose,raw,history):
        base,logit,uv,off,occ,warped,alpha=super().forward(x,first,cmd,prev,p0,pose,raw)
        vis=logit[:,:1].detach().sigmoid()
        views=[self.align(raw,pose,T,y,x,base,vis)for T,y in history]
        (s0,p0,r0),(s1,p1,r1)=views
        # Learn when a surface from four or twelve frames ago is relevant.
        colors=stack(x,base,p0,p1,r0,r1)
        z=self.readback(stack(s0,s1,F.pixel_unshuffle(colors,2))).float()
        weights=torch.cat([z[:,3:4]+1.,z[:,4:5]+r0[:,:1],z[:,5:]+r1[:,:1]],1).softmax(1)
        def hp(a):return a-F.avg_pool2d(a,5,1,2,count_include_pad=False)
        copy=weights[:,1:2]*hp(p0-base)+weights[:,2:3]*hp(p1-base)
        blend=.2+.8*(raw[:,3:4]+vis).clamp_max(1.)
        frame=base+.048*z[:,:3]+.42*blend*copy
        return frame,logit,uv,off,occ,warped,alpha

