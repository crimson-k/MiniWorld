"""Rigid object rendering from a single predicted foreground, with a learned color for unseen surfaces.
Projection uses predicted *relative* motion from commands. No GT is passed to this module.
"""
from causal_surface import stack,pointgrid
from net import conv,stage
from depth_object import Up
from common import E
from read_visible_view import xy
import torch
from torch import nn
from torch.nn import functional as F

def avg(x,k=5):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def tower(c,width=64):
    return nn.Sequential(nn.PixelUnshuffle(2),conv(4*c,width,1),stage(width,2))
def image_head(c,k):
    return nn.Sequential(conv(c,80,1),stage(80,2),nn.Conv2d(80,4*k,3,1,1),nn.PixelShuffle(2))
def unify(x,s):
    v=F.grid_sample(x,s,align_corners=False,padding_mode='border',mode='bicubic')
    return v
def ch(x):return x.permute(0,3,1,2)
def hw(x):return x.permute(0,2,3,1)
def grad(x):return x-avg(x)
class Parallax(nn.Module):
    def __init__(self,register=True):
        super().__init__()
        self.register=register
        self.register_buffer('grid',pointgrid(128,128),persistent=False)
        self.register_buffer('axis',torch.tensor(E[:,2].copy()),persistent=False)
        self.register_buffer('k',torch.tensor([160.,120.]),persistent=False)
        self.register_buffer('hi',torch.tensor([-.055,-.020,-.006,0.,.007,.019,.042,.070,.100,.13]),persistent=False)
        self.register_buffer('dz',torch.tensor([-.120,-.09,-.070,-.044,-.027,-.010,.009,.030,.058,.088]),persistent=False)
        self.source=tower(7)
        self.body=nn.Sequential(conv(64,96,3,2),stage(96,2),conv(96,128,3,2),stage(128,2),Up(128,96),Up(96,64))
        # Overlapping sets in the world-up plane family and source-optical-depth plane family.
        self.emit=nn.Sequential(conv(128,80,1),stage(80,2),nn.Conv2d(80,20*8,1))
        self.paint=nn.Sequential(conv(8+2+2+2+3+3,64),stage(64,2),conv(64,96,3,2),
                                 stage(96,2),Up(96,64))
        self.duv=image_head(64+8+2,11)
        self.light=image_head(64+4*10,7)
        self.observe=tower(18)
        self.reconcile=nn.Sequential(conv(64+64+4*8,96,3,2),stage(96,2),conv(96,128,3,2),stage(128,2),Up(128,88),Up(88,64))
        self.offset=image_head(128,7)
        self.out=image_head(128+4*18,8)
        for m in (self.duv,self.light,self.offset,self.out):
            m[-2].weight.data.mul_(.04);m[-2].bias.data.zero_()
    def coordinates(self,meta,top,origin):
        # Transform an output ray back to the reference. Candidate intersections are solved analytically.
        with torch.autocast('cuda',enabled=False):
            b=len(meta);p,s,r,c=meta.split([3,3,9,1],-1)
            R=r.reshape(b,3,3)
            pix=hw(self.grid)*64.+63.5
            d=origin[:,None,None]+pix-self.k
            ray=torch.cat([d/358.64218,torch.ones_like(d[...,:1])],-1)
            rot=(ray.flatten(1,2)@R).view_as(ray)
            scale=(p[:,2:,None,None])
            ro=p[:,None,:]@R
            base=s[:,None,None]-ro.view(b,1,1,3)
            def depth(normal,offset):
                numerator=(ro*normal).sum(2)+offset
                den=(rot*normal).sum(3)
                den=torch.where(den>0.,den.clamp_min(.055),den.clamp_max(-.055))
                d=numerator[:,:,None,None]/den[:,None]
                return d.clamp(min=scale-.18,max=scale+.18)
            z=torch.cat([depth(self.axis,self.hi),depth(self.k.new_tensor([0.,0.,1.]),self.dz)],1)
            obj=base[:,None]+rot[:,None]*z[...,None]
            grid=(obj[...,:2]/obj[...,2:].clamp_min(.14)*358.64218+self.k-top[:,None,None,None]-63.5)/64.
            uv=(xy(p)-origin)[:,None,None]
            rf=(xy(s)-top)[:,None,None]
            coord=(pix-uv)/48.
            local=(pix-rf)/48.
            return grid,coord,local,rot,base
    def texture(self,f,top,pose,origin):
        b=len(f)
        grid,coord,local,ray,base=self.coordinates(pose,top,origin)
        hidden=self.source(stack(2.*f-1.,ch(local)))
        density=self.emit(stack(hidden,self.body(hidden))).reshape(b*20,8,64,64)
        samples=F.grid_sample(density.float(),F.avg_pool2d(grid.reshape(b*20,128,128,2).permute(0,3,1,2),2).permute(0,2,3,1),align_corners=False)
        samples=samples.view(b,20,8,64,64)
        weights=samples[:,:,0].float().softmax(1)
        vox=(weights[:,:,None]*samples).sum(1)
        maps=F.interpolate(weights,scale_factor=2,mode='bilinear',align_corners=False)
        coord0=(grid*maps[...,None]).sum(1)
        pc=ch(coord)
        sel=unify(f,coord0)
        cond=stack(pc,ch(coord0),ch(ray),ch(sel[:,:3].permute(0,2,3,1)),sel[:,3:5])
        states=self.paint(stack(vox,F.avg_pool2d(cond,2)))
        features=self.duv(stack(states,vox,F.avg_pool2d(pc,2))).float()
        uv=coord0+hw(features[:,:2].tanh())*(5./64.)
        motion=features[:,2:3]
        sm=unify(f,uv)
        detail=unify(grad(f[:,:3]),uv)
        material=self.light(stack(states,F.pixel_unshuffle(stack(sm,detail,features[:,3:5]),2))).float()
        visibility=(motion+material[:,3:4]).sigmoid()*sm[:,4:5].clamp(0.,1.)
        copy=sm[:,:3]+.065*material[:,:3]+.28*torch.tanh(material[:,4:5])*detail
        hidden=features[:,5:8].sigmoid()
        painted=hidden+visibility*(copy-hidden)
        return painted,features[:,8:9],uv,motion,visibility,states,copy
    def forward(self,x,f,top,pose,origin):
        tex,shape,coord,raw,align,h,hard=self.texture(f,top,pose,origin)
        a=self.observe(2.*x-1.)
        pair=stack(tex,tex-x[:,:3],shape.sigmoid(),align)
        cues=self.reconcile(stack(a,h,F.pixel_unshuffle(pair,2)))
        fused=stack(cues,a)
        offsets=self.offset(fused).float()
        shift=offsets[:,:2].tanh()*9.
        g=hw(self.grid+shift/64.)
        maps=unify(stack(tex,shape.sigmoid(),align,hard,ch(coord)),g)
        col,solid,avail,paint,uv=maps.split([3,1,1,3,2],1)
        visibility=offsets[:,2:4]+torch.logit(x[:,3:5].clamp(.04,.96))
        signals=stack(x[:,:3],col,col-x[:,:3],paint,solid,avail,visibility.sigmoid(),offsets[:,4:6])
        post=self.out(stack(fused,F.pixel_unshuffle(signals,2))).float()
        mask=visibility.sigmoid()[:,:1]
        mix=mask*post[:,3:4].sigmoid()*solid.clamp(0.,1.)
        core=x[:,:3]+mix*(col-x[:,:3])
        edge=grad(paint)-grad(core)
        final=core+.05*post[:,:3]+mask*.30*avail.clamp(0.,1.)*post[:,4:5].tanh()*edge
        return final,visibility,tex,shape,coord,raw,align,shift,uv,mix

