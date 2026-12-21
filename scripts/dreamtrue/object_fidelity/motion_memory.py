"""Causal, token-addressable image memory for MiniWorld's native (pre-codec) RGB.
A slot includes a real anchor or ONE generated picture from this episode. There are
no asset IDs, pre-rendered objects, masks, future images or task-dependent heads.
"""
import torch
from torch import nn
from torch.nn import functional as F
from field_memory import FieldMemory,down
from net import conv,stage

def as_channel(x):
    return x.contiguous(memory_format=torch.channels_last)

class AppearanceBank(nn.Module):
    def __init__(self):
        super().__init__()
        # Inspect 8x8 patches anywhere, including regions no longer near the original position.
        self.encode=nn.Sequential(nn.PixelUnshuffle(4),conv(48,64),stage(64,1),conv(64,96,3,2),stage(96,2))
        self.kv=nn.Conv2d(96,128,1)
        self.temp=nn.Parameter(torch.tensor(2.62))
        self.query=nn.Conv2d(96,63,1)
        self.local=nn.Sequential(nn.PixelUnshuffle(2),conv(16*4,48,1),stage(48,2))
        self.merge=nn.Sequential(conv(96+128,128,1),stage(128,2),nn.Conv2d(128,64*4,1),nn.PixelShuffle(2))
        self.up=nn.Sequential(conv(64,64),stage(64,1),nn.Conv2d(64,48*4,1),nn.PixelShuffle(2))
        self.residual=nn.Sequential(conv(96,64,1),stage(64,2),nn.Conv2d(64,28,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.residual[-2].weight)
        nn.init.zeros_(self.residual[-2].bias)

    def forward(self,now,anchor,hist,raw,pre):
        n=len(now)
        patches=torch.cat((now[:,None],anchor[:,None],hist),1)
        h=self.encode(as_channel(patches.flatten(0,1)))
        q=self.query(h.view(n,5,96,30,40)[:,0]).flatten(2).transpose(1,2)
        k,v,mask=self.kv(h).flatten(2).transpose(1,2).view(n,5,1200,128).split((63,64,1),dim=-1)
        # The write gate sees the source frame alone. During inference visibility is entirely predicted.
        score=F.logsigmoid(mask.float()).clamp_min(-4)*.85
        q=F.normalize(q.float(),dim=-1)*self.temp.clamp(1.9,3.45).exp()
        q=torch.cat((q,torch.ones_like(q[:,:,:1])),2)[:,None].to(v)
        k=torch.cat((F.normalize(k.float(),dim=-1),score),3).to(v)
        def read(slot):
            key=k[:,slot].flatten(1,2).contiguous()[:,None]
            value=v[:,slot].flatten(1,2).contiguous()[:,None]
            attn=F.scaled_dot_product_attention(q,key,value,scale=1.)
            return attn.transpose(2,3).reshape(n,64,30,40)
        context=self.merge(as_channel(torch.cat((h.view(n,5,96,30,40)[:,0],read(slice(1,2)),read(slice(2,5))),1)))
        local=torch.cat((now,raw-now,raw-down(raw,5),hist[:,0]-now,anchor-now,pre.float().sigmoid()),1)
        a=self.local(as_channel(local))
        gain=self.residual(torch.cat((a,self.up(context)),1)).float()
        # Preserve the motion already generated. Restore fine residuals without copying object pose.
        w=gain[:,6:].sigmoid()
        shift=.08*gain[:,:3]+.052*(gain[:,3:6]-down(gain[:,3:6],5))
        return raw+w*shift,mask.squeeze(-1).reshape(n,5,30,40)

class ShortMemory(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.channel=FieldMemory()
        self.read=AppearanceBank() if mode in ('patch','detail') else None
    def forward(self,current,first,render,history,ablate='all'):
        if ablate in ('empty','first'):history=current[:,None].expand(-1,3,-1,-1,-1)
        if ablate in ('empty','history'):first=current
        # Drop the same slots from both paths before branch-specific regularization.
        if self.training:
            r=torch.rand(len(current),1,1,1,device=current.device)
            first=torch.where(r<.08,current,first)
            history=torch.where((r>.92)[:,None],current[:,None],history)
        y,seg,flow=self.channel(current,first,render,history)
        m=None
        if self.read is not None:y,m=self.read(current,first,history,y,seg)
        return y,seg,m
