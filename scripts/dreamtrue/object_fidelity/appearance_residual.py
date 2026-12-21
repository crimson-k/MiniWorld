"""Conditional flow in a small residual, never a new world-model motion prior."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from surface_lookup import pool,fmt

class ResidualFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.PixelUnshuffle(2),conv(22*4,64,1),stage(64,2))
        self.reduce=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.deep=nn.Sequential(conv(96,128,3,2),stage(128,3),conv(128,4*80,1),nn.PixelShuffle(2))
        self.merge=nn.Sequential(conv(176,96,1),stage(96,2),conv(96,4*64,1),nn.PixelShuffle(2))
        self.cond=nn.Sequential(nn.Linear(7,128),nn.SiLU(),nn.Linear(128,512))
        self.out=nn.Sequential(conv(128,64,1),stage(64,2),nn.Conv2d(64,12,1),nn.PixelShuffle(2))

    def forward(self,x,state,t):
        frame,paint,base,alpha,visible,shape=x
        high=lambda u:u-pool(u,5)
        observed=torch.cat((frame-.5,paint-frame,base-frame,high(frame)*4.,high(base)*4.,
                            alpha,visible,shape,state,t.expand(-1,-1,*frame.shape[2:])),1)
        z=t.flatten(1)*torch.pi
        time=torch.cat([z]+[f(z*j)for j in (1.,2.,4.)for f in (torch.cos,torch.sin)],1)
        tone=self.cond(time)
        a,b,c=tone.split((128,192,192),-1)
        def mod(u,v):
            bias,gain=v[:,:,None,None].chunk(2,1)
            return u*(1.+.35*gain)+.35*bias
        h=mod(self.encoder(fmt(observed)),a)
        mid=mod(self.reduce(h),b)
        deep=self.deep(mid)
        read=self.merge(fmt(torch.cat((deep,mod(mid,c)),1)))
        return self.out(fmt(torch.cat((read,h),1))).float()
