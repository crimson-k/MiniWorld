"""Patch appearance transfer. Keys are learned clean-surface embeddings.
At deployment, the only instance-specific sources are the first image,
its predicted visibility and the causal current forecast. The training
dictionary contains anonymous 4x4 detail codes and learned image descriptors.
"""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from video_patch_motion import cat,high,sharp,smooth
def norm(x):
    return torch.sqrt(x.square()+.000009)
def patch(y):
    return F.pixel_unshuffle(y.float(),4)
def field(y):
    return F.pixel_shuffle(y.float(),4)
def flatten(x):
    return x.flatten(2).transpose(1,2)
class TextureKey(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(nn.PixelUnshuffle(2),conv(4*9,56,1),stage(56,1),
            nn.PixelUnshuffle(2),conv(4*56,88,1),stage(88,1),nn.Conv2d(88,64,1))
        self.lookup=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(27+5+6+6+6),80,1),stage(80,3),
            nn.PixelUnshuffle(2),conv(4*80,144,1),stage(144,3),nn.Conv2d(144,64,1))
        self.reconstruction=nn.Sequential(conv(64,104,1),conv(104,120,1),nn.Conv2d(120,48*2,1))
    def memory(self,y):
        return F.normalize(self.vision(cat(y-.5,high(y))).float(),dim=1)
    def query(self,x,uv,first):
        donor=F.grid_sample(first,(uv-63.5)/64.,mode='bicubic',align_corners=False).clamp(0.,1.)
        obs=cat(x-.5,donor-.5,high(x[:,:3]),high(donor[:,:3]),high(x[:,5:8]))
        return F.normalize(self.lookup(obs).float(),dim=1)
    def decode(self,k):
        y=self.reconstruction(k*6.).float()
        a,b=y.chunk(2,1)
        return field(a)*.2+.5,field(b)*.06
    def forward(self,x,uv,first,gt):
        key=self.memory(gt);query=self.query(x,uv,first)
        return key,query,self.decode(key),self.decode(query)

