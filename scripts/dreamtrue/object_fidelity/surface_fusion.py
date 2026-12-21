"""Causal, within-episode dual-frequency fusion. No annotations in forward or mode choice."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from recall import blur,grey,morph

class SurfaceFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift=nn.Sequential(conv(32*4,72,1),stage(72,3))
        self.focus=nn.Sequential(conv(72,96,3,2),stage(96,3),conv(96,72*4,1),nn.PixelShuffle(2))
        self.emit=nn.Sequential(conv(144,72,1),stage(72,3),nn.Conv2d(72,20*4,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.emit[-2].bias)
        self.emit[-2].weight.data.mul_(.04)

    def forward(self,z,aperture=1.):
        x,mr,body,banks=z.split((6,3,3,20),1)
        cur=x[:,:3]
        seen=x[:,3:4]
        full=x[:,4:5]
        banks=banks.unflatten(1,(4,5))
        slots=banks[:,:,:3]
        display=banks[:,:,3:4]
        memories=torch.cat((display*(slots-cur[:,None])*4,banks[:,:,3:]),2).flatten(1,2)
        inp=torch.cat((x,4*(mr-cur),4*(body-cur),memories),1)
        small=self.lift(F.pixel_unshuffle(inp,2).contiguous(memory_format=torch.channels_last))
        a=self.emit(torch.cat((small,self.focus(small)),1)).float()
        sources=torch.cat((slots,body[:,None],cur[:,None]),1)
        prior=torch.cat((display.squeeze(2).clamp_min(1e-6).log(),torch.zeros_like(seen),torch.zeros_like(seen)),1)
        prior=prior-6.*blur((sources-mr[:,None]).abs().mean(2),5)
        prior[:,:4]-=.35
        def choose(x):return torch.cat((x+prior,torch.zeros_like(seen)),1).softmax(1)[:,:6,None]
        slow=choose(a[:,:6]-1.8)
        fast=choose(a[:,6:12]-.64)
        diff=(sources-mr[:,None])
        low=blur(diff.flatten(0,1),5).view_as(diff)
        delta=(low*slow).sum(1)
        texture=((diff-low)*fast).sum(1)
        detail=a[:,15:18]
        correction=.057*a[:,12:15]
        contrast=(mr-blur(mr,3))*a[:,18:19].tanh()
        support=morph(seen,7)
        # A predicted silhouette never overwrites a fully occluded object surface.
        protect=1.-.87*(full-seen).clamp(0.,1.)
        support=(.63*seen+.37*support)*protect
        high=.070*(detail-blur(detail,5))+contrast+texture
        residual=correction+delta
        result=(mr+(residual+high*aperture)*support).clamp(0,1)
        return result,a[:,19:20],fast,slow
