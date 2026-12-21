"""Second memory read at the MiniWorld / Wan decoder boundary.
The live inputs are the completed latent group and a private per-trajectory memory of past groups.
Only the first latent is a real observation. No video ID, teacher mask or actor pose is an input.
"""
from net import conv,stage
from latent_reader import LatentReader,analyze
import torch
from torch import nn
from torch.nn import functional as F
import os
from pathlib import Path

class TimeRead(nn.Module):
    """Cross-attend to appearance from the anchor, recent motion and a less occluded prior view."""
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(conv(48,96,1),stage(96,1))
        self.proj=nn.Sequential(conv(96,96,1),nn.Conv2d(96,128,1))
        self.query=nn.Conv2d(160,64,1)
        self.gain=nn.Parameter(torch.tensor(2.5))
        self.merge=nn.Sequential(conv(128,128,1),stage(128,1))
    def forward(self,h,z,valid,slot_weight):
        # z is [B,4,48,15,20]. Slot 0 is immutable and the other slots precede the query.
        b,r=z.shape[:2]
        memory=self.read(z.flatten(0,1).contiguous(memory_format=torch.channels_last))
        kv=self.proj(memory).flatten(2).transpose(1,2)
        k,v=kv.chunk(2,-1)
        features=k.view(b,r,300,64)
        raw=v.view(b,r,300,64)
        q=self.query(h).flatten(2).transpose(1,2)
        q=F.normalize(q.float(),dim=2)
        k=F.normalize(features.float(),dim=3)
        # A confidence bias on the key limits writes during occlusion.
        score=(.001+valid.flatten(2)).log()*.67
        q=torch.cat((q*self.gain.float().clamp(1.5,3.55).exp(),torch.ones_like(q[:,:,:1])),2)
        k=torch.cat((k,score[:,:,:,None]),3)
        q=F.pad(q,(0,7))
        k=F.pad(k,(0,7))
        def attend(key,val):
            a=F.scaled_dot_product_attention(q[:,None].to(val),key[:,None].to(val),val[:,None],scale=1.)
            return a.squeeze(1).transpose(1,2).reshape(b,64,15,20)
        f=attend(k[:,0],raw[:,0].contiguous())*slot_weight[:,0]
        hist=attend(k[:,1:].flatten(1,2).contiguous(),raw[:,1:].flatten(1,2).contiguous())*slot_weight[:,1]
        return self.merge(torch.cat((f,hist),1).contiguous(memory_format=torch.channels_last))

class MemoryDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.paired=nn.Sequential(conv(48*5+4,160,1),stage(160,2))
        self.lookup=TimeRead()
        self.join=nn.Sequential(conv(288,192,1),stage(192,4))
        self.decoder=nn.Sequential(conv(192+160,160,1),stage(160,2),nn.Conv2d(160,98,1))
        self.decoder[-1].weight.data.mul_(.03)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self,now,refs,visible,mode='all'):
        # No past/current information from any other episode can enter this computation.
        b=len(now)
        active=now.new_ones((b,2,1,1,1))
        if self.training:
            draw=torch.rand((b,1,1,1),device=now.device)
            active[:,0]=(draw>.14)
            active[:,1]=(draw<.83)&(draw>.06)
        if mode in ('empty','first'):active[:,1]=0
        if mode in ('empty','history'):active[:,0]=0
        enabled=torch.cat((active[:,:1],active[:,1:].expand(-1,3,-1,-1,-1)),1)
        bank=torch.lerp(now[:,None],refs,enabled)
        valid=visible*enabled
        x=torch.cat((now,(bank-now[:,None]).flatten(1,2),valid.squeeze(2)),1)
        f=self.paired(x.contiguous(memory_format=torch.channels_last))
        keys=self.lookup(f,bank,valid,active)
        h=self.join(torch.cat((f,keys),1))
        detail,pull,visible,accept=self.decoder(torch.cat((h,f),1)).float().split((48,48,1,1),1)
        change=detail*.18+.20*pull.tanh()*(bank[:,1]-now)
        return change*accept.sigmoid(),visible

def reference_table(v,conf,start):
    # For each timestep choose a quality-controlled far slot from earlier frames in the same video.
    n=len(v)
    t=torch.arange(n,device=v.device)
    history=[]
    for at in t.split(512):
        eligible=(t[None,:]>=start[at,None])&(t[None,:]<at[:,None]-4)
        best=conf[None].expand(len(at),-1).masked_fill(~eligible,-1).max(1)
        old=torch.where(best.values>.56,best.indices,start[at])
        history.append(torch.stack((start[at],torch.maximum(start[at],at-1),torch.maximum(start[at],at-4),old),1))
    j=torch.cat(history)
    assert ((j>=start[:,None])&(j<=torch.maximum(start,t-1)[:,None])).all()
    return j

def new_reader():
    m=LatentReader().cuda().eval().to(memory_format=torch.channels_last).requires_grad_(False)
    m.load_state_dict(torch.load(Path(os.environ['mem'])/'reader.pt',map_location='cpu',weights_only=True)['net'])
    return m

@torch.no_grad()
def screen(reader,x,start):
    vals=[];confidence=[]
    for i in torch.arange(len(x),device=x.device).split(96):
        n=len(i)
        # Keep convolution batch sizes identical at the right edge of a truncated stream.
        # Duplicate the last known query; no following sample is used as padding.
        i=torch.cat((i,i[-1:].expand(96-n)))
        j=torch.maximum(i-1,start[i])
        with torch.autocast('cuda',torch.bfloat16):
            p=reader(x[i].float(),x[j].float(),x[start[i]].float())
        mask,conf,_=analyze(p)
        vals.append(mask[:n])
        confidence.append(conf[:n])
    return torch.cat(vals),torch.cat(confidence)

@torch.no_grad()
def apply_memory(model,reader,z,mode='all',strength=1.,focus=0.):
    # Batch the independent queries for an exact vectorized replay. All source offsets are causal.
    start=torch.zeros(len(z),device=z.device,dtype=torch.long)
    visible,conf=screen(reader,z,start)
    ref=reference_table(z,conf,start)
    out=[z[:1].float()]
    for ix in torch.arange(1,len(z),device=z.device).split(24):
        n=len(ix)
        ix=torch.cat((ix,ix[-1:].expand(24-n)))
        x=z[ix].float()
        with torch.autocast('cuda',torch.bfloat16):
            delta,obj=model(x,z[ref[ix]].float(),visible[ref[ix]],mode)
        gate=F.max_pool2d(obj.sigmoid(),3,1,1)
        out.append((x+strength*delta*(1.-focus+focus*gate))[:n])
    return torch.cat(out,0)
