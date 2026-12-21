"""Causal write gate. Inputs are 48 x 15 x 20 MiniWorld latent maps only."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

class LatentReader(nn.Module):
    """Takes the completed group, last group and anchor. No task-specific parameters."""
    def __init__(self,w=112):
        super().__init__()
        self.stem=conv(48,64,1)
        self.mix=nn.Sequential(conv(64*4,w,1),stage(w,2))
        self.context=nn.Sequential(conv(w,160,3,2),stage(160,2),conv(160,128,1))
        self.local=nn.Sequential(conv(w+128,w,1),stage(w,2),nn.Conv2d(w,3*16,1))
    def forward(self,x,prev,first):
        # All chunks processed with strictly causal features. No future states.
        a,b,c=self.stem(torch.cat([x,prev,first],0).contiguous(memory_format=torch.channels_last)).chunk(3,0)
        h=self.mix(torch.cat([a,c,a-b,a-c],1))
        d=F.interpolate(self.context(h),size=(15,20),mode='nearest')
        return F.pixel_shuffle(self.local(torch.cat([h,d],1)).float(),4)

def analyze(scores, threshold=.63):
    # Visible contour, full support, and sharp visible part at 4 px spacing.
    visible,whole,usable=scores.float().sigmoid().split(1,1)
    usable=torch.minimum(visible,usable)
    whole=torch.maximum(whole,visible)
    confidence=usable.square().sum((1,2,3))/whole.sum((1,2,3)).clamp(min=9)
    loc=F.avg_pool2d(usable,4,4)
    vote=F.max_pool2d(usable,4,4)
    mask=loc*.80+vote*.20
    return mask,confidence,confidence>=threshold
