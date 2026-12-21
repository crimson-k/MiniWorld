"""Causal, first-observation material transport, learned occlusion and feature-space decoding.
This extends JointRender without modifying its weights on disk, its evaluator, or the frozen global module.
"""
import torch
from torch import nn
import torch.nn.functional as F
from joint_surface_frame import JointRender
from causal_surface import stack
from net import conv,stage

def blur(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def mid(x):return x-blur(x,5)
def fine(x):return x-blur(x,3)
class MaterialWarp(JointRender):
    def __init__(self,transfer=True):
        super().__init__()
        self.transfer=transfer
        self.pre=nn.Sequential(conv(4*36,72,1),stage(72,2))
        self.cctx=nn.Sequential(conv(72,96,3,2),stage(96,2),conv(96,96,3,2),
                                stage(96,2),nn.Conv2d(96,4*64,1),nn.PixelShuffle(2))
        self.merge=nn.Sequential(conv(136,88,1),stage(88,2))
        self.register=nn.Sequential(nn.Conv2d(88,14*4,1),nn.PixelShuffle(2))
        self.refine=nn.Sequential(conv(88+4*14,80,1),stage(80,2),nn.Conv2d(80,4*8,1),nn.PixelShuffle(2))
        for layer in (self.register[0],self.refine[-2]):
            layer.weight.data.mul_(.08)
            nn.init.zeros_(layer.bias)
        self.register_buffer('spokes',torch.tensor([[0.,0.],[-1.,0.],[1.,0.],[0.,-1.],[0.,1.]]),persistent=False)
    def forward(self,x,first,cmd,prev,p0,pose):
        base,logit,uv,off,occ,warped,alpha=super().forward(x,first,cmd,prev,p0,pose)
        # Extract texture before the interpolation, to preserve the reference sampling phase.
        n,_,h,w=x.shape
        luv=uv.detach()
        delta=luv*self.centre-.5
        phase=delta-delta.round()
        keys=stack(x,base,warped,first,prev,cmd,logit.sigmoid(),alpha,occ.sigmoid(), # 23
                   4*mid(warped),4*mid(base),3*(x-prev), # 32
                   off*.08,phase.permute(0,3,1,2)) # 36
        a=self.pre(F.pixel_unshuffle(keys,2))
        f=self.merge(stack(a,F.interpolate(self.cctx(a),scale_factor=2,mode='nearest')))
        dz=self.register(f).float()
        with torch.autocast('cuda',enabled=False):
            # Shared subpixel registration, then four smaller deviations in the reference plane.
            center=uv+dz[:,:2].permute(0,2,3,1).tanh()*3./self.centre
            diff=dz[:,2:10].permute(0,2,3,1).reshape(n,h,w,4,2).tanh()*2
            candidates=torch.cat([center[:,:,:,None],center[:,:,:,None]+(self.spokes[1:]+diff)/self.centre],3)
            src=stack(first,mid(first),fine(first),p0)
            samp=F.grid_sample(src,candidates.flatten(2,3),align_corners=False)
            samp=samp.view(n,10,h,w,5)
            ctr=samp[...,0]
            kernel=torch.cat([dz[:,10:11]*0+1.8,dz[:,10:]],1).permute(0,2,3,1).softmax(-1)
            smooth=(samp*kernel[:,None]).sum(-1)
            mask=ctr[:,9:]
            if not self.transfer:mask=mask*0
            moved=ctr[:,:3]
            material=ctr[:,3:6]+.25*ctr[:,6:9]+.6*(ctr[:,:3]-smooth[:,:3])
            visible=logit[:,:1].sigmoid()
            where=(logit[:,1:].sigmoid()+visible).clamp_max(1.)
            pred=stack(moved,4*material,3*(smooth[:,:3]-base),3*fine(base),mask,visible)
        z=self.refine(stack(f,F.pixel_unshuffle(pred,2))).float()
        avail=mask*visible*torch.sigmoid(occ+z[:,6:7])
        gate=torch.sigmoid(z[:,3:4]-.25)*avail
        # Visible face content can be transported independently of local illumination and robot texture.
        local=material*(1.+z[:,4:5].tanh()*.45)
        out=base+gate*(local-mid(base))
        out=out+(.4*z[:,5:6].tanh())*fine(base)
        out=out+.036*z[:,:3]+(avail*torch.sigmoid(z[:,7:8]-2.))*(blur(moved,5)-blur(base,5))
        return out,logit,center,off,occ+z[:,6:7],moved,gate

