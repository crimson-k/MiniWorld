"""Refine a generated preview with a conditional flow in RGB. No reference poses or boxes."""
import torch
from torch import nn
import torch.nn.functional as F
from net import conv,stage
from causal_surface import stack,pointgrid

class PreviewFlow(nn.Module):
    def __init__(self):
        super().__init__()
        # Input 3 current + 3 first + 4 render + 3 previous + 3 iterated image + 3 deltas
        # x3 + temporal code (4), alpha and 2 grid coordinates = 32 channels.
        self.l0=nn.Sequential(conv(32,48,5,2),stage(48,2))
        self.l1=nn.Sequential(conv(48,80,3,2),stage(80,2))
        self.l2=nn.Sequential(conv(80,144,3,2),stage(144,3))
        self.l3=nn.Sequential(conv(144,256,3,2),stage(256,4))
        self.d2=nn.Sequential(conv(400,160,1),stage(160,2))
        self.d1=nn.Sequential(conv(240,96,1),stage(96,2))
        self.d0=nn.Sequential(conv(144,64,1),stage(64,2))
        self.read=nn.Conv2d(64,24,1)
        self.detail=nn.Sequential(conv(64+60,48),stage(48,2),nn.Conv2d(48,12,1))
        for layer in (self.read,self.detail[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.register_buffer('coords',pointgrid(240,320),persistent=False)
    def forward(self,x,first,cmd,prev,view,t):
        p=(cmd[:,3:]!=0).float()
        code=torch.cat([t,t*t,torch.sin(t*3.14159265),torch.cos(t*3.14159265)],1).expand(-1,-1,*x.shape[-2:])
        ft=stack(x,first,cmd,prev,view,(view-x)*20,(first-x)*3,(x-prev)*6,code,p,self.coords.expand(len(x),-1,-1,-1))
        a=self.l0(ft);b=self.l1(a);c=self.l2(b);d=self.l3(c)
        def up(f,g):return stack(F.interpolate(f,scale_factor=2,mode='nearest'),g)
        h=self.d0(up(self.d1(up(self.d2(up(d,c)),b)),a))
        q=F.pixel_shuffle(self.read(h).float(),2)
        # Restore pixels from the first frame only when supported by the current preview.
        dist=F.avg_pool2d((x-first).abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)
        keep=(q[:,3:4]+.25-22.*dist).sigmoid()
        update=(first-x)*keep+.083*q[:,:3]
        detail=F.pixel_unshuffle(stack(x,update,view-x,prev-x,keep*(first-x)),2)
        delta=F.pixel_shuffle(self.detail(stack(h,detail)).float(),2)
        return update+.042*delta,q[:,4:6],keep

    def integrate(self,x,first,cmd,prev,nsteps):
        current=x
        for j in range(nsteps):
            t=x.new_full((len(x),1,1,1),j/nsteps)
            step,_,_=self(x,first,cmd,prev,current,t)
            current=current+step/nsteps
        return current

