"""Retrieve material support for a new frame from the first observation and three earlier generated images.
Input BGR cameras, [0,1], commands BGR+depth, no annotation. Both attention paths share image features.
History vectors index visible texture only; no coordinate prediction head or physical dynamics.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

def smooth(x,k=3):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def layout(x):
    return x.contiguous(memory_format=torch.channels_last)
class PatchSurfaceBank(nn.Module):
    def __init__(self):
        super().__init__()
        # 240x320 -> 60x80 -> 30x40 -> 15x20. Read one identity vector per 16x16 image tile.
        self.body=nn.Sequential(nn.PixelUnshuffle(4),conv(48,64,1),stage(64,1),
                 conv(64,80,3,2),stage(80,1),conv(80,96,3,2),stage(96,2))
        self.addr=nn.Conv2d(96,64,1)
        self.value=nn.Conv2d(96,96,1)
        self.score=nn.Conv2d(96,1,1)
        # Separate first and dynamic reads. Per query a no-match slot allows refusal.
        self.query=nn.Conv2d(96,64,1)
        self.guard=nn.Parameter(torch.tensor([2.15,2.15]))
        self.mix=nn.Sequential(conv(288,192,1),stage(192,2),nn.Conv2d(192,96*4,1),nn.PixelShuffle(2),
                conv(96,96,3),nn.Conv2d(96,64*4,1),nn.PixelShuffle(2))
        # Current image, causal field-memory read, its high-pass band, commands, predicted visible
        # object, interframe differences, appearance difference from the anchor. 23 channels.
        self.local=nn.Sequential(nn.PixelUnshuffle(4),conv(16*23,96,1),stage(96,2))
        self.decode=nn.Sequential(conv(160,128,1),stage(128,2),nn.Conv2d(128,64*4,1),nn.PixelShuffle(2),
                 conv(64,64),stage(64,2),nn.Conv2d(64,7*4,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.decode[-2].weight)
        nn.init.zeros_(self.decode[-2].bias)
    def forward(self,x,first,fk,history,base,vis,variant='both'):
        n=len(x)
        mats=torch.cat((x[:,None],first[:,None],history),1)
        maps=self.body(layout(mats.flatten(0,1)))
        block=maps.reshape(n,5,96,15,20)
        q=self.query(block[:,0]).flatten(2).transpose(1,2)
        def flatten(m):return m.flatten(2).transpose(1,2).reshape(n,5,300,-1)
        k=F.normalize(flatten(self.addr(maps)).float(),dim=-1)
        q=F.normalize(q.float(),dim=-1)
        v=flatten(self.value(maps))
        conf=flatten(self.score(maps)).float().squeeze(-1)
        def get(slot,kind,skip):
            key=k[:,slot].flatten(1,2)
            attn=(q@key.transpose(-2,-1)).float()
            weight=F.logsigmoid(conf[:,slot].flatten(1,2)[:,None])
            dot=attn*12+weight
            skipvalue=self.guard[kind].expand(n,300,1)
            a=torch.cat([dot,skipvalue],-1).softmax(-1)
            bank=v[:,slot].flatten(1,2)
            read=(a[:,:,:-1].to(bank)@bank).transpose(1,2).reshape(n,96,15,20)
            if skip:read=read*0.
            return read,attn
        anchor,ak=get(slice(1,2),0,variant=='noanchor')
        dynamic,dk=get(slice(2,5),1,variant=='nodynamic')
        cues=self.mix(layout(torch.cat([block[:,0],anchor,dynamic],1)))
        l=torch.cat([x,base,base-smooth(base),fk,vis.sigmoid(),x-first,
                     x-history[:,0],x-history[:,1]],1)
        local=self.local(layout(l))
        res=self.decode(torch.cat([local,cues],1)).float()
        # The history changes only the residual, gated by confidence.
        alpha=res[:,6:7].sigmoid()
        y=base+alpha*(.08*res[:,:3].tanh()+.055*(res[:,3:6]-smooth(res[:,3:6])))
        return y,conf,ak,dk
