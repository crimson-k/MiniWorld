"""Dense retrieval of historical visual surface coordinates from two RGB views.
Inputs are BGR images in [0,1]. No training geometry, masks, object category or task index in forward.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

def pool(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def look(x,field,mode='bilinear'):
    return F.grid_sample(x.float(),field.permute(0,2,3,1).float(),mode=mode,padding_mode='zeros',align_corners=False)
def up(x,size=128):
    return F.interpolate(x.float(),size=(size,size),mode='bilinear',align_corners=False)
def grid(n):
    v=(torch.arange(n)+.5)*2/n-1
    yy,xx=torch.meshgrid(v,v,indexing='ij')
    return torch.stack((xx,yy),0).unsqueeze(0)
def fmt(x):
    return x.contiguous(memory_format=torch.channels_last)
class SurfaceLookup(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('pixel',grid(128),persistent=False)
        self.register_buffer('base',grid(32),persistent=False)
        self.start=nn.Sequential(nn.PixelUnshuffle(2),conv(24,48,1),stage(48,1))
        self.l1=nn.Sequential(conv(48,64,3,2),stage(64,1))
        self.l2=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.l3=nn.Sequential(conv(96,128,3,2),stage(128,2))
        self.desc=nn.Sequential(conv(64+96+128,128,1),stage(128,1),conv(128,128,3),nn.Conv2d(128,128,1))
        self.temp=nn.Parameter(torch.tensor(3.26))
        self.temperature_min=2.6
        self.coarse=nn.Sequential(conv(135,96,1),stage(96,3),conv(96,64,3),nn.Conv2d(64,4,1))
        self.detail=nn.Sequential(conv(68,48,1),stage(48,2),nn.Conv2d(48,4*4,1),nn.PixelShuffle(2))
        for last in (self.coarse[-1],self.detail[-2]):
            nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
    def forward(self,current,past):
        b=len(current)
        # Extract shared descriptors at every fourth pixel in both views.
        pair=torch.cat((current,past))
        stem=self.start(fmt(torch.cat((pair-.5,3*(pair-pool(pair,5))),1)))
        low=self.l1(stem);mid=self.l2(low);deep=self.l3(mid)
        desc=self.desc(fmt(torch.cat((low,up(mid,32),up(deep,32)),1)))
        q,k=F.normalize(desc.float().flatten(2),dim=1).chunk(2)
        logits=torch.bmm(q.transpose(1,2).contiguous(),k)*self.temp.clamp(self.temperature_min,4.1).exp()
        alpha=logits.float().softmax(-1)
        first,second=low.chunk(2)
        grid=self.base.expand(b,-1,-1,-1)
        # Keep fractional coordinates in fp32. Only feature exchange uses BF16.
        with torch.autocast('cuda',enabled=False):
            points=torch.bmm(grid.flatten(2),alpha.transpose(1,2)).reshape_as(grid)
        features=torch.bmm(second.flatten(2),alpha.transpose(1,2).to(second)).reshape_as(first)
        peak=alpha.amax(-1).reshape(b,1,32,32)
        coarse=self.coarse(fmt(torch.cat((first,features,grid,points,points-grid,peak),1))).float()
        offsets=points-grid+.12*coarse[:,:2].tanh()
        flow=self.pixel+up(offsets)
        # Re-sample the historical surface once at full resolution for appearance recovery.
        rough=look(past,flow)
        data=F.pixel_unshuffle(torch.cat((current,rough,current-rough,3*(current-pool(current,5)),3*(rough-pool(rough,5))),1),2)
        aux=torch.cat((grid,offsets,coarse),1)
        detail=self.detail(fmt(torch.cat((data,up(aux,64)),1))).float()
        final=flow+.047*detail[:,:2].tanh()
        trust=up(coarse[:,2:])+detail[:,2:]
        return final,trust,logits,offsets
