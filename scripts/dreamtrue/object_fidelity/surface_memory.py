"""Learned visibility-conditioned fusion of registered first-view and past image evidence.
Frame-local forward consumes generated pixels only. No metadata, trajectory labels or target images.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

def avg(x,k=5):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)

class SurfaceMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(conv(26*4,64),stage(64,2))
        self.reduce=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.low=nn.Sequential(conv(96,128,3,2),stage(128,3),
                              nn.Conv2d(128,384,1),nn.PixelShuffle(2))
        self.mid=nn.Sequential(conv(192,96,1),stage(96,1),nn.Conv2d(96,256,3,padding=1),nn.PixelShuffle(2))
        self.high=nn.Sequential(conv(128,64,1),stage(64,2),nn.Conv2d(64,4*16,3,padding=1))
        nn.init.zeros_(self.high[-1].bias)
        self.high[-1].weight.data.mul_(.05)

    def forward(self,x,ref,mode='all'):
        # x [B,6,H,W] generated BGR, visible/full predictions, robot depth.
        # ref [B,4,5,H,W] aligned BGR + own visibility/full predictions.
        curr=x[:,:3]
        vis=x[:,3:4]
        if mode=='off':
            ref=torch.zeros_like(ref)
        elif mode=='first':
            ref=torch.cat((ref[:,:1],torch.zeros_like(ref[:,1:])),1)
        elif mode=='past':
            ref=torch.cat((torch.zeros_like(ref[:,:1]),ref[:,1:]),1)
        delta=ref[:,:,:3]-curr[:,None]
        valid=ref[:,:,3:4]
        gap=delta.abs().mean(2)
        query=torch.cat((x,torch.cat([delta*valid*4,ref[:,:,3:]],2).flatten(1,2)),1)
        h=self.read(F.pixel_unshuffle(query,2).contiguous(memory_format=torch.channels_last))
        m=self.reduce(h)
        u=self.mid(torch.cat((self.low(m),m),1))
        raw=F.pixel_shuffle(self.high(torch.cat((u,h),1)).float(),2)
        # If every memory is unreliable the learned keep-current token remains available.
        zero=torch.zeros_like(vis)
        bias=(valid.squeeze(2).clamp_min(1e-8)).log()-3.*gap-3.*avg(gap)
        dl,dh=raw[:,0:4],raw[:,4:8]
        soft=lambda v:torch.cat((v+bias,zero),1).softmax(1)[:,:4,None]
        lo=soft(dl-.8)
        hi=soft(dh-.6)
        detail=delta.flatten(0,1)
        smooth=avg(detail).view_as(delta)
        diff=(lo*smooth+hi*(delta-smooth)).sum(1)
        # Confidence is predicted per pixel; no arbitrary mixing across an occluder.
        perimeter=F.max_pool2d(vis,7,1,3)
        support=.65*vis+.35*perimeter
        residual=.06*raw[:,8:11]+.045*(raw[:,11:14]-avg(raw[:,11:14],3))
        strength=raw[:,14:15].tanh()
        contrast=strength*(curr-avg(curr,3))
        colour=(diff*(.65+.35*vis)+residual+contrast)*support
        return (curr+colour).clamp(0,1),hi.squeeze(2),lo.squeeze(2),raw[:,15:16]
