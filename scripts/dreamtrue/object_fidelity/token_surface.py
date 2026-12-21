"""Dense first-view memory read inside MiniWorld; no labels enter this module."""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
import os
output=Path(os.environ['runroot'])/'dense_tokens'
def grid():
    v,u=torch.meshgrid((torch.arange(15)+.5)/15,(torch.arange(20)+.5)/20,indexing='ij')
    return torch.stack([u,v],-1).reshape(1,300,2)*2.-1.

class SurfaceRead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.question=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.SiLU(),nn.Linear(128,96))
        self.ref=nn.Sequential(nn.Linear(50,192),nn.SiLU(),nn.Linear(192,192))
        self.gate=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3))
        self.inject=nn.Linear(96,width,bias=False)
        # The original generator is initially left untouched.
        nn.init.zeros_(self.inject.weight)
        self.register_buffer('xy',grid())
    def forward(self,x,first):
        b=len(first)
        n=len(x)//b
        # [B*T,300,D] attends to the 300 image cells only from its own first frame.
        query=self.question(x).reshape(b,n*300,96)
        k,v=self.ref(torch.cat((first,self.xy.expand(b,-1,-1)),2)).chunk(2,-1)
        sim=(F.normalize(query,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2))*15.
        ref=(sim.softmax(-1)@v).reshape(len(x),300,96)
        logits=self.gate(x)
        exposure=(.05+.95*torch.sigmoid(logits[:,:,2:]))
        residual=self.inject(ref*exposure)
        return x+residual.to(x.dtype),(sim.view(b,n,300,300),logits.view(b,n,300,3))

class DenseSurface(nn.Module):
    def __init__(self,net):
        super().__init__()
        width=net.x_embedder.proj.out_channels
        # C's 16+16 recurrent slots remain active; this extra path retains spatial detail.
        levels=net.vace.layers[-3:]
        self.layers=nn.ModuleDict({str(i):SurfaceRead(width)for i in levels})
        self.traces={}
        self.source=None
        net.object_memory.input.register_forward_pre_hook(self.capture)
        for i in levels:
            net.object_memory.readers[str(i)].register_forward_hook(self.listener(str(i)))
    def capture(self,layer,inputs):
        value=inputs[0]
        # The seed has shape [B,300,48], while subsequent updates are [B,k,300,48].
        if value.ndim==3:
            assert value.shape[1:]==(300,48)
            self.source=value.detach()
    def listener(self,i):
        def apply(layer,inputs,x):
            assert self.source is not None
            z,rec=self.layers[i](x,self.source)
            if self.training:self.traces[i]=rec
            return z
        return apply
    def clear(self):self.source=None;self.traces.clear()

