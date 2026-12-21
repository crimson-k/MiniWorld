"""Spatial memory that generates detail from the initial and historical images.
No direct color or derivative skip from the query to the decoded surface.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from surface_lookup import fmt,pool

def detail(x):
    y=x.mean(1,True)
    return torch.cat([y-pool(y,k) for k in (3,5,9)],1)

class MemoryBottleneck(nn.Module):
    def __init__(self):
        super().__init__()
        # 128 x 128 query -> 16 x 16 shape features. No encoder skip.
        self.pose=nn.Sequential(nn.PixelUnshuffle(2),conv(12,40,1),stage(40,1),conv(40,64,3,2),stage(64,2),
                                conv(64,96,3,2),stage(96,3),conv(96,64,1))
        # Each observation provides 1024 addressable 4 x 4 memory entries.
        self.ref=nn.Sequential(nn.PixelUnshuffle(2),conv(24,48,1),stage(48,1),conv(48,80,3,2),stage(80,2))
        self.kv=nn.Sequential(conv(80,80,1),nn.Conv2d(80,128,1))
        self.position=nn.Sequential(conv(64,96,1),stage(96,2),conv(96,256,1),nn.PixelShuffle(2))
        self.q=nn.Conv2d(64,48,1)
        self.decoder=nn.Sequential(conv(224,112,1),stage(112,3),conv(112,224,1),nn.PixelShuffle(2),
                                   stage(56,3),nn.Conv2d(56,36,1),nn.PixelShuffle(2))
        self.temp=nn.Parameter(torch.tensor([2.65,2.65]))
        self.gate=nn.Sequential(conv(80,48,1),nn.Conv2d(48,1,1))
    def forward(self,x,slots):
        # x: current forecast. slots: an immutable first view and two past forecasts.
        b,n=slots.shape[:2]
        assert n==3
        q=self.position(self.pose(fmt(x-.5)))
        anchor=slots.flatten(0,1)
        memory=self.ref(fmt(torch.cat((anchor-.5,4.*(anchor-pool(anchor,5))),1)))
        gate=self.gate(memory).float().sigmoid()
        k,v=self.kv(memory).flatten(2).transpose(1,2).split((48,80),2)
        key=F.normalize(k.float(),dim=2)
        confidence=(.025+gate.flatten(2).transpose(1,2)).log()
        key=F.pad(torch.cat((key,confidence),2),(0,7)).unflatten(0,(b,n))
        value=v.unflatten(0,(b,n))
        # Attend separately so repeated past views cannot dilute the initial reference.
        query=F.normalize(self.q(q).flatten(2).transpose(1,2).float(),dim=2)
        def retrieve(j,s):
            search=F.pad(torch.cat((query*self.temp[j].clamp(1.9,3.45).exp(),torch.ones_like(query[:,:,:1])),2),(0,7))
            keys=key[:,s].flatten(1,2)
            values=value[:,s].flatten(1,2)
            ans=F.scaled_dot_product_attention(search[:,None].to(values),keys[:,None].to(values),
                    values[:,None],scale=1.)
            return ans[:,0].transpose(1,2).reshape(b,80,32,32)
        a=retrieve(0,slice(0,1))
        h=retrieve(1,slice(1,None))
        color,frequency,visible,whole,shade=self.decoder(fmt(torch.cat((q,a,h),1))).float().split((3,3,1,1,1),1)
        # A separate trainable wavelet branch can reproduce sub-pixel edge contrast.
        low=color.sigmoid()
        high=.12*(frequency-pool(frequency,5))
        y=low+high
        return y,high,visible,whole,shade,gate.view(b,n,1,32,32)
