"""Causal MiniWorld memory, decoded once per frame.
Three rolling slots hold generated RGB at -4,-16,-40. A fourth holds the first observation.
Each slot is independently matched at every pixel. No cropped GT, object ID or camera oracle.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net_rgb import CameraRestorer
from net import conv,stage

def down(x,k=5):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)

class FieldMemory(CameraRestorer):
    def __init__(self):
        super().__init__()
        # 4 snapshots * (RGB + luma disagreement) + current BGR + 4 robot command channels.
        self.slots=nn.Sequential(conv(23,48,5,2),stage(48,2),conv(48,64,3,2),stage(64,2))
        self.register=nn.Sequential(conv(160,96,1),stage(96,2),nn.Conv2d(96,4*16,1),nn.PixelShuffle(2))
        self.write=nn.Sequential(conv(64,96,3),stage(96,1),nn.Conv2d(96,96,1))
        self.readout=nn.Sequential(conv(48+16,48),stage(48,2),nn.Conv2d(48,4*8,1))
        for layer in [self.write[-1],self.register[-2],self.readout[-1]]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        y,x=torch.meshgrid((torch.arange(240)+.5)/120-1,(torch.arange(320)+.5)/160-1,indexing='ij')
        self.register_buffer('xy',torch.stack((x,y),-1)[None],persistent=False)
        self.register_buffer('unit',torch.tensor([1/160.,1/120.])[None,None,None],persistent=False)

    def forward(self,current,first,render,history,ablate=None):
        n=len(current)
        # Ablations replace disabled inputs before every pathway including skip connections.
        if ablate in ('empty','first'):history=current[:,None].expand(-1,3,-1,-1,-1)
        if ablate in ('empty','history'):first=current
        if self.training:
            draw=torch.rand((n,1,1,1),device=current.device)
            first=torch.where(draw<.07,current,first)
            history=torch.where((draw<.18)[:,None],current[:,None],history)
        arm=render[:,3:4]
        present=(arm>0).float()
        robot=torch.cat((render[:,:3]*present,arm),1)
        diff=current-first
        left=history[:,0]-current
        right=history[:,1]-current
        def gap(d):return down(d.abs().mean(1,keepdim=True))
        wl,wr=torch.exp(-10*gap(left)),torch.exp(-10*gap(right))
        features=torch.cat((current,first,robot,present,diff,self.coords.expand(n,-1,-1,-1),left,right,wl,wr),1)
        a=self.down1(self.stem(features.contiguous(memory_format=torch.channels_last)))
        b=self.down2(a)
        slots=torch.cat((first[:,None],history),1)
        delta=slots-current[:,None]
        match=torch.cat([current,robot,delta.flatten(1,2),delta.abs().mean(2)*5],1)
        store=self.slots(match.contiguous(memory_format=torch.channels_last))
        field=self.register(torch.cat((b,store),1))
        b=b+self.write(store)
        c=self.down3(b)
        d=self.down4(c)
        up=lambda x,y:torch.cat((F.interpolate(x,scale_factor=2,mode='nearest'),y),1)
        u=self.up1(up(self.up2(up(self.up3(up(d,c)),b)),a))
        y=F.pixel_shuffle(self.out(u).float(),2)
        anchor=torch.exp(-7*gap(diff)-3*diff.abs().mean(1,keepdim=True))*y[:,3:4].sigmoid()
        base=current-anchor*diff+.115*y[:,:3]
        details=torch.cat((current,base-current,(left*wl+right*wr)*.5),1)
        residual=F.pixel_shuffle(self.sharp(F.pixel_unshuffle(details,2).contiguous(memory_format=torch.channels_last)).float(),2)
        base=base+.044*residual
        # Bounded local patch lookup. Flow is never projected forward: shifts index old pixels only.
        field_hr=F.interpolate(field.float(),scale_factor=2,mode='bilinear',align_corners=False)
        flow=field_hr[:,:8].reshape(-1,2,240,320).tanh()*4.5
        grid=self.xy+flow.permute(0,2,3,1)*self.unit
        warped=F.grid_sample(slots.flatten(0,1),grid,padding_mode='border',align_corners=False).reshape(n,4,3,240,320)
        gap=(warped-current[:,None]).abs().mean(2)
        trust=-8*down(gap)-2.5*gap
        inc=F.pixel_shuffle(self.readout(torch.cat((u,field),1)).float(),2)
        weight=torch.cat((field_hr[:,8:12]+trust,torch.zeros_like(arm)),1).softmax(1)
        mapped=((warped-current[:,None])*weight[:,:4,None]).sum(1)
        hi=(mapped-down(mapped,3))
        out=base+inc[:,:1].tanh()*mapped+inc[:,1:2].tanh()*hi+inc[:,2:5]*.06+.035*(inc[:,5:8]-down(inc[:,5:8],3))
        return out,y[:,4:5],flow

def new_field():
    from pathlib import Path
    import os
    z=FieldMemory().to('cuda',memory_format=torch.channels_last)
    src=Path(os.environ['mem'])/'texture.pt'
    state=torch.load(src,map_location='cpu',weights_only=True)['net']
    hit,unused=z.load_state_dict(state,strict=False)
    assert all(n.startswith(('slots.','write.','register.','readout.'))for n in hit)
    assert all(n.startswith(('memory.','adjust.','tone.'))for n in unused)
    return z,state
