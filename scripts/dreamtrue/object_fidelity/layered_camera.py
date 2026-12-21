"""Reference-conditioned object appearance volume. The decoder reads no asset or object identity."""
import torch
from torch import nn
import torch.nn.functional as F
from causal_surface import pointgrid,stack
from net import conv,stage

def lift(ci,co,n=1):
    return nn.Sequential(conv(ci,co*4,3),nn.PixelShuffle(2),stage(co,n))

class CameraPlanes(nn.Module):
    """Infer three orthogonal feature planes from the initial photograph, in initial camera axes."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.PixelUnshuffle(2),conv(7*4,48),stage(48,2),
            conv(48,80,3,2),stage(80,2),conv(80,112,3,2),stage(112,2),
            conv(112,192,3,2),stage(192,2))
        self.to_planes=nn.Sequential(lift(192,144),lift(144,96),nn.Conv2d(96,3*20,1))
        self.lens=nn.Sequential(nn.Linear(7,128),nn.SiLU(),nn.Linear(128,192))
        self.surf=nn.Sequential(conv(20*3+3+4,48,1),conv(48,40,1),nn.Conv2d(40,1+32,1))
        self.appearance=nn.Sequential(conv(32+4+4+3,112),stage(112,3),
            lift(112,80,2),nn.Conv2d(80,4*16,3,padding=1),nn.PixelShuffle(2))
        self.register_buffer('z',torch.linspace(-.126,.126,28),persistent=False)
        self.register_buffer('rays',pointgrid(32,32).permute(0,2,3,1),persistent=False)
        self.register_buffer('pix',pointgrid(128,128),persistent=False)
    def transform(self,meta):
        # Rays are cast from the current crop, transformed into the initial object frame.
        c,s,p,q,R,confidence=meta.split((2,2,3,3,9,1),1)
        p0=meta.new_tensor([160.,120.])
        with torch.autocast('cuda',enabled=False):
            xy=(self.rays+1.)*64.-.5+c[:,None,None]
            d=torch.cat([(xy-p0)/358.64218,torch.ones_like(xy[...,:1])],-1)
            z=p[:,2,None]+self.z[None,:]
            world=d[:,None,:,:]*z[:,:,None,None,None]-p[:,None,None,None]
            rel=(world.flatten(1,3)@R.view(-1,3,3)).view_as(world)
            src=rel+q[:,None,None,None]
            uv=((src[...,:2]/src[...,2:].clamp_min(.15)*358.64218+p0-s[:,None,None,None])+.5)/64.-1.
            vec=torch.cat([q*5.,s/128,(q[:,:2]/q[:,2:].clamp_min(.15)*358.64218+p0-s)/64.-1.],1)
        return rel/.145,uv,vec
    def forward(self,f,meta):
        b=len(f);nx=len(self.z)
        rel,uv,lens=self.transform(meta)
        l=self.encode(stack(f*2.-1.,self.pix.expand(b,-1,-1,-1)))
        img=self.to_planes(l+self.lens(lens)[:,:,None,None])
        planes=img.view(b,3,20,32,32).flatten(0,1)
        with torch.autocast('cuda',enabled=False):
            samples=torch.stack([rel[...,[0,1]],rel[...,[0,2]],rel[...,[1,2]]],1).view(3*b,nx*32,32,2)
            features=F.grid_sample(planes.float(),samples,align_corners=False).view(b,60,nx*32,32)
            back=F.grid_sample(f[:,:4],uv.flatten(1,2),align_corners=False)
            loc=rel.flatten(1,2).permute(0,3,1,2)
        z=self.surf(stack(features,loc,back)).float().view(b,33,nx,32,32)
        with torch.autocast('cuda',enabled=False):
            keep=(rel.abs().amax(-1)<1.).float()
            alpha=(z[:,0]-4.).sigmoid()*keep
            survive=(1.-alpha+1e-7).cumprod(1)
            opacity=1.-survive[:,-1:]
            w=alpha*F.pad(survive[:,:-1],(0,0,0,0,1,0),value=1.)
            memory=(z[:,1:]*w[:,None]).sum(2)
            dense=(back.view(b,4,nx,32,32)*w[:,None]).sum(2)
            pos=(uv*w[...,None]).sum(1).permute(0,3,1,2)
            depth=(w*self.z[None,:,None,None]).sum(1,keepdim=True)
            unit=(rel*w[...,None]).sum(1).permute(0,3,1,2)
        pixel=self.appearance(stack(memory,dense,opacity,pos,depth*10.,unit)).float()
        return pixel,opacity,pos

class Layered(nn.Module):
    def __init__(self):
        super().__init__()
        self.canonical=CameraPlanes()
        self.register_buffer('grid',pointgrid(128,128),persistent=False)
        self.estimate=nn.Sequential(nn.PixelUnshuffle(2),conv((21+16+2)*4,80),stage(80,2))
        self.low=nn.Sequential(conv(80,112,3,2),stage(112,2),conv(112,160,3,2),stage(160,2),
            lift(160,112),lift(112,64))
        self.flow=nn.Sequential(conv(80+64,80),stage(80,2),nn.Conv2d(80,4*6,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.flow[-2].weight)
        nn.init.zeros_(self.flow[-2].bias)
        self.refine=nn.Sequential(nn.PixelUnshuffle(2),conv((21+16+6)*4,80),stage(80,3),
            nn.Conv2d(80,4*5,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.refine[-2].weight)
        nn.init.zeros_(self.refine[-2].bias)
    def forward(self,x,f,meta):
        direct=x[:,18:21]
        img,density,pos=self.canonical(f,meta)
        first=img[:,:3].sigmoid()
        # Allow small screen-space alignment using this frame only.
        g=self.grid.expand(len(x),-1,-1,-1)
        q=self.estimate(stack(x*2.-1.,img.detach(),g))
        correction=self.flow(stack(q,self.low(q))).float()
        offset=10.*correction[:,:2].tanh()
        aligned=F.grid_sample(img,(g+offset/64.).permute(0,2,3,1),align_corners=False)
        visible=correction[:,2:3]
        raw=self.refine(stack(x*2.-1.,aligned,correction)).float()
        layer=(aligned[:,:3]+.45*raw[:,:3]).sigmoid()
        prob=aligned[:,3:4].sigmoid()
        confidence=(raw[:,3:4]+correction[:,3:4]-1.6).sigmoid()
        support=F.max_pool2d(x[:,14:15],13,1,6)
        gate=support*prob*confidence*visible.sigmoid()
        y=direct+gate*(layer-direct)
        return y,(first,img[:,3:4],density,pos,offset,visible,layer,confidence)

