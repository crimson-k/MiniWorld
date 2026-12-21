"""Jointly reconstruct the generated frame and a view warped from frame zero.
Motion is inferred from the first RGB and commanded kinematics only.
"""
from preview_surface_flow import PreviewFlow
from causal_surface import stack
from net import conv,stage
import torch
from torch import nn
from torch.nn import functional as F
from common import E

class JointRender(PreviewFlow):
    def __init__(self):
        super().__init__()
        self.guide=nn.Sequential(conv(27,56,3,2),stage(56,2),nn.Conv2d(56,48,1))
        self.surface=nn.Sequential(conv(112,80),stage(80,2),nn.Conv2d(80,4*12,1),nn.PixelShuffle(2))
        self.light=nn.Sequential(conv(64+48,64),stage(64,2),nn.Conv2d(64,4*4,1),nn.PixelShuffle(2))
        for layer in (self.guide[-1],self.surface[-2],self.light[-2]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.register_buffer('centre',torch.tensor([160.,120.]),persistent=False)
        self.register_buffer('z_off',torch.tensor([-.078,-.042,-.007]),persistent=False)
        self.register_buffer('h_off',torch.tensor([-.005,.041,.092]),persistent=False)
        self.register_buffer('vertical',torch.tensor(E[:,2].copy()),persistent=False)
    def view_samples(self,first,p0,pose):
        pos,old,rot,reliability=pose.split([3,3,9,1],1)
        b=len(pose)
        with torch.autocast('cuda',enabled=False):
            k=self.centre
            pix=self.coords.permute(0,2,3,1)*k-.5
            uv=pix/358.64218
            ray=torch.cat((uv,torch.ones_like(uv[...,:1])),3)
            rotation=rot.reshape(b,3,3)
            normal=rotation@self.vertical
            bias=(normal*pos).sum(1)
            nd=(normal[:,None,None]*ray).sum(3)
            denom=torch.where(nd>=0.,nd.clamp_min(.08),nd.clamp_max(-.08))
            plane=(bias[:,None]+self.h_off)[:,:,None,None]/denom[:,None]
            z=pos[:,2,None,None,None]
            flat=z+self.z_off[None,:,None,None]
            depths=torch.cat([flat.expand_as(plane),z+(plane-z).clamp(-.14,.14)],1)
            world=ray[:,None]*depths[...,None]-pos[:,None,None,None]
            newp=(world.flatten(1,3)@rotation).view_as(world)+old[:,None,None,None]
            grid=(newp[...,:2]/newp[...,2:].clamp_min(.15)*358.64218+.5)/k
            disp=(pix-(pos[:,:2]/pos[:,2:].clamp_min(.2)*358.64218)[:,None,None])/40.
            samples=F.grid_sample(stack(first,p0),grid.flatten(1,2),mode='bilinear',align_corners=False)
            samples=samples.view(b,4,6,240,320).flatten(1,2)
            confidence=reliability[:,:,None,None].sigmoid().expand(-1,-1,240,320)
            features=stack(2*samples-1,disp.permute(0,3,1,2).clamp(-2,2),confidence)
        return grid,features
    def forward(self,x,first,cmd,prev,p0,pose):
        b=len(x)
        grid,feat=self.view_samples(first,p0,pose)
        t=x.new_zeros((b,1,1,1))
        p=(cmd[:,3:]!=0).float()
        code=torch.cat([t,t,t,1.-t],1).expand(-1,-1,*x.shape[-2:])
        ft=stack(x,first,cmd,prev,x,x*0.,(first-x)*3,(x-prev)*6,code,p,self.coords.expand(b,-1,-1,-1))
        a=self.l0(ft)+self.guide(feat)
        low=self.l1(a);mid=self.l2(low);bottom=self.l3(mid)
        def up(f,g):return stack(F.interpolate(f,scale_factor=2,mode='nearest'),g)
        h=self.d0(up(self.d1(up(self.d2(up(bottom,mid)),low)),a))
        q=F.pixel_shuffle(self.read(h).float(),2)
        dist=F.avg_pool2d((x-first).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)
        keep=(q[:,3:4]+.25-22.*dist).sigmoid()
        update=(first-x)*keep+.083*q[:,:3]
        detail=F.pixel_unshuffle(stack(x,update,x*0.,prev-x,keep*(first-x)),2)
        delta=F.pixel_shuffle(self.detail(stack(h,detail)).float(),2)
        direct=x+update+.042*delta
        m=self.surface(stack(h,a)).float()
        # Interpolate estimated depths then learn a subpixel registration correction.
        base=(grid*m[:,:6].softmax(1)[...,None]).sum(1)
        off=11*m[:,6:8].tanh()
        uv=base+off.permute(0,2,3,1)/self.centre
        warp=F.grid_sample(stack(first,p0),uv,mode='bilinear',align_corners=False)
        warped=warp[:,:3]
        light=self.light(stack(h,F.pixel_unshuffle(stack(x,direct,warped,warp[:,3:],m[:,8:10]),2))).float()
        alpha=(light[:,3:]+m[:,9:10]-1.5).sigmoid()*q[:,4:5].sigmoid()*m[:,8:9].sigmoid()*warp[:,3:]
        out=direct+alpha*(warped-direct)+.055*light[:,:3]
        return out,q[:,4:6],uv,off,m[:,8:9],warped,alpha

