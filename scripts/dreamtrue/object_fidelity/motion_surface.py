"""A displacement-constrained video memory with a conditional detail decoder.
The model consumes current forecasts, predicted silhouettes, and older visible
material from the same episode. Its critic is never called at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from surface_lookup import fmt,pool,grid

def grey(x):
    return x.mean(1,True)

class MotionSurface(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.PixelUnshuffle(2),conv(60,48,1),stage(48,2))
        self.trunk=nn.Sequential(conv(48,72,3,2),stage(72,2),conv(72,96,3,2),stage(96,2))
        self.pattern=nn.Sequential(nn.PixelUnshuffle(2),conv(28,40,1),stage(40,1),conv(40,64,3,2),stage(64,2))
        self.key=nn.Conv2d(64,80,1)
        self.query=nn.Conv2d(96,32,1)
        self.width=nn.Parameter(torch.tensor(2.83))
        self.shape=nn.Sequential(conv(192,128,1),stage(128,4),conv(128,256,1),nn.PixelShuffle(2),
                                 stage(64,1),conv(64,192,1),nn.PixelShuffle(2))
        self.blend=nn.Sequential(conv(96,64,1),stage(64,3),nn.Conv2d(64,32,1),nn.PixelShuffle(2))
        self.blend[-2].weight.data.mul_(.05)
        nn.init.zeros_(self.blend[-2].bias)
        self.register_buffer('xy',grid(128),persistent=False)
    def forward(self,x,hist):
        # x: B,9,128,128. hist: B,3,4,128,128 (anchor, previous and older memory).
        raw=x[:,:3];base=x[:,6:9];m=x[:,3:4]
        batch=len(x)
        now=torch.cat((x-.5,4.*(raw-base),4.*(base-pool(base,5))),1)
        h=self.stem(fmt(now));f=self.trunk(h)
        old=hist.flatten(0,1);ink=old[:,:3]
        code=self.pattern(fmt(torch.cat((old-.5,4.*(ink-pool(ink,5))),1)))
        key,value=self.key(code).flatten(2).transpose(1,2).unflatten(0,(batch,3)).split((32,48),-1)
        q=F.normalize(self.query(f).flatten(2).transpose(1,2).float(),dim=-1)
        q=F.pad(torch.cat((q*self.width.clamp(1.8,3.5).exp(),torch.ones_like(q[:,:,:1])),2),(0,7))
        conf=(F.avg_pool2d(old[:,3:4],4).view(batch,3,-1,1)+.025).log()
        key=F.pad(torch.cat((F.normalize(key.float(),dim=-1),conf),-1),(0,7)).to(value)
        def read(a,b):
            s=F.scaled_dot_product_attention(q[:,None].to(value),key[:,a:b].flatten(1,2)[:,None],
                     value[:,a:b].flatten(1,2)[:,None],scale=1.)
            return s[:,0].transpose(1,2).reshape(batch,48,16,16)
        guided=self.shape(fmt(torch.cat((f,read(0,1),read(1,3)),1)))
        displacement,paint,detail=self.blend(fmt(torch.cat((guided,h),1))).float().split((2,3,3),1)
        m=F.max_pool2d(m,3,1,1).clamp(0,1)
        flow=1.3*torch.tanh(displacement)
        grid=(self.xy.to(flow)+flow/64.).permute(0,2,3,1)
        warped=F.grid_sample(base,grid,mode='bilinear',padding_mode='border',align_corners=False)
        color=.094*torch.tanh(paint)
        pattern=.18*torch.tanh(detail-pool(detail,5))
        offset=(warped-base+color+pattern)*m
        return base+offset,flow,pattern*m,color*m

def sn(layer):
    return nn.utils.parametrizations.spectral_norm(layer)

class FrequencyCritic(nn.Module):
    """Separate local spatial and temporal tests with a single hidden trunk."""
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(sn(nn.Conv2d(20,48,3,1,1)),nn.LeakyReLU(.15),
                               sn(nn.Conv2d(48,64,3,2,1)),nn.LeakyReLU(.15),
                               sn(nn.Conv2d(64,96,3,2,1)),nn.LeakyReLU(.15))
        self.single=nn.Sequential(sn(nn.Conv2d(96,96,3,1,1)),nn.LeakyReLU(.15),sn(nn.Conv2d(96,1,1)))
        self.pair=nn.Sequential(sn(nn.Conv2d(192,128,3,1,1)),nn.LeakyReLU(.15),sn(nn.Conv2d(128,1,1)))
    def forward(self,rgb):
        # Inputs are [frame 1 ... frame N, its preceding sample 1 ... sample N].
        grey_rgb=grey(rgb)
        detail=rgb-pool(rgb,5)
        decor=grey_rgb-pool(grey_rgb,11)
        feat=torch.cat((grey_rgb-.5,detail*5.,decor*3.),1)
        a=self.read(fmt(F.pixel_unshuffle(feat,2)))
        x,y=a.chunk(2,0)
        return self.single(a).float(),self.pair(torch.cat((x,y),1)).float()
