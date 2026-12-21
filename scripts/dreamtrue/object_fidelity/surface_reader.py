"""Image- and command-only visibility map. The mask and its confidence control both writing and reading."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

class SurfaceReader(nn.Module):
    """[current image, initial image, rendered robot] => two 320x240 Bernoulli maps."""
    def __init__(self,w=32):
        super().__init__()
        self.start=nn.Sequential(conv(11,w,5,2),stage(w,1))
        self.l2=nn.Sequential(conv(w,w*2,3,2),stage(w*2,2))
        self.l3=nn.Sequential(conv(w*2,w*4,3,2),stage(w*4,2))
        self.l4=nn.Sequential(conv(w*4,w*5,3,2),stage(w*5,3))
        self.r3=nn.Sequential(conv(w*9,w*3,1),stage(w*3,1))
        self.r2=nn.Sequential(conv(w*5,w*2,1),stage(w*2,2))
        self.r1=nn.Sequential(conv(3*w,w,1),stage(w,1))
        self.head=nn.Conv2d(w,8,1)
    def forward(self,frame,first,fk):
        x=torch.cat((frame,first,fk,(fk[:,3:4]>0).float()),1)
        a=self.start(x.contiguous(memory_format=torch.channels_last))
        b=self.l2(a)
        c=self.l3(b)
        d=self.l4(c)
        join=lambda up,lo:torch.cat((F.interpolate(up,scale_factor=2,mode="nearest"),lo),1)
        z=self.r1(join(self.r2(join(self.r3(join(d,c)),b)),a))
        return F.pixel_shuffle(self.head(z).float(),2)
