"""Infer the reference pivot by voting from visible foreground, and use a calibrated table plane.
No object type or scene ID is observed. This standalone predictor sees the first image only.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from common import E
from read_visible_view import xy,unproject

class AnchorVote(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(conv(8,40),stage(40,1))
        self.mid=nn.Sequential(conv(40,64,3,2),stage(64,2))
        self.inner=nn.Sequential(conv(64,96,3,2),stage(96,2),conv(96,128,3,2),stage(128,2))
        self.coarse=nn.Sequential(conv(128+64,72),stage(72,2))
        self.output=nn.Sequential(conv(72+40,56),stage(56,2),nn.Conv2d(56,4,1))
        pix=torch.arange(64)*2.+.5
        self.register_buffer("locations",torch.stack(torch.meshgrid(pix,pix,indexing='xy'),0)[None])
        self.register_buffer('column',torch.as_tensor(E[:,2].copy(),dtype=torch.float))
        self.reference=float(E[:,3]@E[:,2])+.74
    def forward(self,x,base):
        frame=self.locations+base[:,:,None,None]
        norm=(frame-x.new_tensor([160.,120.])[None,:,None,None])/200.
        mass=x[:,4:5].square()
        z0=mass.sum((2,3),keepdim=True).clamp_min(.5)
        center=(frame*mass).sum((2,3),keepdim=True)/z0
        d=((frame-center).square().sum(1,keepdim=True)+1.).sqrt()
        whole=torch.cat([2*x-1.,norm,d/56],1).contiguous(memory_format=torch.channels_last)
        a=self.trunk(whole)
        b=self.mid(a)
        c=self.inner(b)
        def up(x,y):return torch.cat([F.interpolate(x,scale_factor=y,mode='nearest')],1)
        f=self.coarse(torch.cat([b,up(c,4)],1))
        v=self.output(torch.cat([a,up(f,2)],1)).float()
        votes=torch.cat([frame+v[:,:2]*20.,v[:,2:3]*.035],1)
        w=mass*(v[:,3:4].sigmoid()+.03)
        loc=(votes*w).sum((2,3))/w.sum((2,3)).clamp_min(.05)
        base2=loc[:,:2]
        ray=unproject(base2,torch.ones_like(base2[:,:1]))
        h=loc[:,2:]
        z=(self.reference+h)/(ray*self.column).sum(1,True).clamp(max=-.05)
        estimate=ray*z
        if self.training:return estimate,votes,mass
        return estimate

