"""Project a visible reference into the estimated camera frame. No simulator object or labels are used."""
import torch
from torch import nn
from torch.nn import functional as F
from causal_surface import stack,pointgrid
from net import conv,stage

def up(x,k=2):
    return F.interpolate(x,scale_factor=k,mode='bilinear',align_corners=False)

class AppearanceField(nn.Module):
    def __init__(self,project=True):
        super().__init__();self.project=project
        self.ref=nn.Sequential(nn.PixelUnshuffle(2),conv(20,48),stage(48,2),conv(48,80,3,2),stage(80,2),nn.Conv2d(80,56,1))
        self.low=nn.Sequential(nn.PixelUnshuffle(2),conv(92,64),stage(64,1))
        self.mid=nn.Sequential(conv(64,96,3,2),stage(96,1))
        self.deep=nn.Sequential(conv(96,144,3,2),stage(144,3),conv(144,512,1),nn.PixelShuffle(2))
        self.vote=nn.Sequential(conv(224,96),stage(96,1),nn.Conv2d(96,24+15,1))
        self.fuse=nn.Sequential(conv(224+32+5,112),stage(112,3),conv(112,64*4,1),nn.PixelShuffle(2))
        self.read=nn.Sequential(conv(128,80),stage(80,2),nn.Conv2d(80,4*9,1),nn.PixelShuffle(2))
        self.sharp=nn.Sequential(conv(4*18,64),stage(64,2),nn.Conv2d(64,12,1),nn.PixelShuffle(2))
        for m in (self.read[-2],self.sharp[-2]):
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        self.register_buffer('grid',pointgrid(128,128),persistent=False)
        self.register_buffer('base',pointgrid(32,32).permute(0,2,3,1),persistent=False)
        self.register_buffer('depths',torch.linspace(-.098,.084,15),persistent=False)
    def project_planes(self,vec):
        # vec = [crop origin (2), reference origin (2), current centre (3),
        # reference centre (3), current/initial rotation (9), confidence (1)].
        corner,seed,center,first,R,quality=vec.split([2,2,3,3,9,1],1)
        with torch.autocast('cuda',enabled=False):
            middle=vec.new_tensor([160.,120.])
            p=(self.base+1.)*64.-.5+corner[:,None,None]
            ray=torch.cat([(p-middle)/358.64218,torch.ones_like(p[...,:1])],-1)
            z=center[:,2,None]+self.depths[None,:]
            world=ray[:,None]*z[:,:,None,None,None]-center[:,None,None,None]
            src=(world.flatten(1,3)@R.reshape(-1,3,3)).view_as(world)+first[:,None,None,None]
            xy=src[...,:2]/src[...,2:].clamp_min(.1)*358.64218+middle-seed[:,None,None,None]
            coords=(xy+.5)/64.-1.
        return coords
    def forward(self,x,f,meta):
        # x is current and preceding generated crop, arm render, visual masks and direct estimate.
        b=len(x)
        direct=x[:,18:21]
        first=self.ref((f*2.-1).contiguous(memory_format=torch.channels_last))
        a=self.low(stack(x*2.-1,self.grid.expand(b,-1,-1,-1)))
        m=self.mid(a)
        junction=stack(m,self.deep(m))
        query,offsets=self.vote(junction).float().split((24,15),1)
        planes=self.project_planes(meta)
        if not self.project:planes=self.base[:,None].expand_as(planes)
        with torch.autocast('cuda',enabled=False):
            facts=F.grid_sample(first.float(),planes.flatten(1,2),mode='bilinear',align_corners=False).view(b,56,15,32,32)
            K,V=facts.split([24,32],1)
            scores=(F.normalize(query,dim=1)[:,:,None]*F.normalize(K,dim=1)).sum(1)*9.+offsets
            inside=(planes.abs().amax(-1)<=1).float()
            w=(scores-8*(1-inside)).softmax(1)
            vis=(w*inside).sum(1,keepdim=True)
            memory=(w[:,None]*V).sum(2)
            pos=(planes*w[...,None]).sum(1).permute(0,3,1,2)
            vote=(w*self.depths[None,:,None,None]).sum(1,keepdim=True)*10.
        confidence=meta[:,-1:,None,None].sigmoid().expand(-1,-1,32,32)
        latent=self.fuse(stack(junction,memory,pos.clamp(-2,2),vis,vote,confidence))
        z=self.read(stack(a,latent)).float()
        uv=up(pos,4)+.22*z[:,:2].tanh()
        picked=F.grid_sample(f,uv.permute(0,2,3,1).float(),padding_mode='zeros',align_corners=False)
        change=(picked[:,:3]-direct)
        allowed=(z[:,2:3]-3.).sigmoid()*picked[:,3:4]
        center=x[:,14:15]
        roi=F.max_pool2d(center,13,1,6)
        gate=roi*(z[:,3:4]+.5).sigmoid()
        shift=change*allowed+.10*z[:,4:7]
        near=stack(direct,x[:,:3],picked[:,:3],shift,change,x[:,13:16])
        residual=self.sharp(F.pixel_unshuffle(near,2)).float()
        out=direct+gate*(shift+.05*residual)
        return out,(uv,z[:,2:4],z[:,7:9],picked[:,:3],roi)

