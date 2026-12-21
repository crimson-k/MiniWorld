"""Causal detail lookup on the observed first view and up to three completed views.
Inputs are the current forecast and the earlier references. Reference correspondence is
taught by a separate training routine, never by the target image at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from recall import grey,blur

def fold(z):return F.pixel_unshuffle(z,4).flatten(2).transpose(1,2)
def unpatch(y):return F.pixel_shuffle(y.transpose(1,2).reshape(len(y),48,32,32),4)
def pool(x):return F.avg_pool2d(x,4,4).flatten(1)
def color(x):return torch.cat((x,grey(x)),1)
def views(x):
    rgb=x[:,:3]
    high=(rgb-blur(rgb,7))*4.
    support=x[:,3:5]
    return torch.cat((rgb,support,high),1)
def channels(x):return x.contiguous(memory_format=torch.channels_last)

class ReadAppearance(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometric=nn.Sequential(nn.PixelUnshuffle(2),conv(32,48,1),stage(48,2),conv(48,80,3,2),stage(80,2))
        self.query=nn.Sequential(conv(160,96,1),stage(96,2),nn.Conv2d(96,64,1))
        self.key=nn.Sequential(conv(80,80,1),stage(80,1),nn.Conv2d(80,64,1))
        self.temperature=nn.Parameter(torch.tensor(3.04))
        self.combine=nn.Sequential(conv(96,64,1),stage(64,4),conv(64,48),stage(48,1),nn.Conv2d(48,32,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.combine[-2].weight)
        nn.init.zeros_(self.combine[-2].bias)
        axis=torch.arange(32).float()
        coord=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).flatten(0,1)
        sq=(coord[:,None]-coord[None]).square().sum(-1)
        self.register_buffer('cost',torch.sqrt(sq+1.)-1.,persistent=False)
    def affinity_prior(self,refs):
        seen=pool(refs.flatten(0,1)[:,3:4]).view(len(refs),4,-1)
        prior=-1.42*self.cost
        quality=(seen+.00002).log().clamp_max(0)*1.4
        quality[:,0]+=.4
        return quality[:,None].flatten(2),prior.repeat(1,4)
    def forward(self,x,refs,body,phase='all',amp=1.):
        if phase=='first':refs=torch.cat((refs[:,:1],torch.zeros_like(refs[:,1:])),1)
        b=len(x)
        # Four-by-four tiles; 1024 queries with four banks of 1024 source patches each.
        now=views(x)
        target=views(torch.cat((body,x[:,3:5]),1))
        sources=refs.flatten(0,1)
        r=views(sources)
        features=self.geometric(channels(torch.cat((now,target,r))))
        cur,val,old=features.split((b,b,4*b))
        q=self.query(torch.cat((cur,val),1)).flatten(2).transpose(1,2)
        k=self.key(old).flatten(2).transpose(1,2).reshape(b,4096,64)
        q=F.normalize(q.float(),dim=2);k=F.normalize(k.float(),dim=2)
        scale=self.temperature.clamp(2.15,3.85).exp()
        content=torch.bmm(q,k.transpose(1,2)).float()
        prior,dist=self.affinity_prior(refs)
        raw=content*scale+prior+dist
        # Keep a few candidates so the decoder retains crisp detail even during large rotations.
        logits,indices=raw.topk(5,2,sorted=True)
        values=fold(sources[:,:3]).reshape(b,4096,48)
        patches=values[torch.arange(b,device=x.device)[:,None,None],indices]
        probabilities=torch.softmax(logits*1.30,dim=2)
        memory=unpatch((probabilities[...,None]*patches).sum(2))
        winner=unpatch(patches[:,:,0])
        conf=probabilities[...,0].view(b,1,32,32)
        sim=logits[...,0].view(b,1,32,32)/scale
        def hi(y):return y-blur(y,5)
        lookup=torch.cat((x,body,winner,memory,hi(body)*5,hi(memory)*5,
                          F.interpolate(torch.cat((conf,sim,conf*sim),1),scale_factor=4,mode='nearest')),1)
        assert lookup.shape[1]==24
        proposal=self.combine(channels(F.pixel_unshuffle(lookup,2))).float()
        rawgate,rawdetail=proposal[:,6:7],proposal[:,7:8]
        v=x[:,3:4].clamp(0,1)
        trusted=(amp*(rawgate-1.25).sigmoid()*v).clamp(0,1)
        proposed=memory+.085*proposal[:,:3]
        texture=hi(proposal[:,3:6])*.071
        shift=texture+.013*proposal[:,3:6]
        # No prediction can be written on a hidden surface. The original model decides motion.
        out=body+trusted*(proposed-body)+v*(.4+rawdetail.sigmoid())*shift
        return out.clamp(0,1),raw,indices,rawgate
