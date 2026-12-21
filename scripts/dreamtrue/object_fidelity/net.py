"""Shared convolutional blocks used by the RGB and memory models."""
import torch
from torch import nn
from torch.nn import functional as F

def conv(a,b,k=3,s=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU(inplace=True))
class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.op=nn.Sequential(conv(w,w),nn.Conv2d(w,w,3,padding=1,bias=False),nn.BatchNorm2d(w))
        nn.init.constant_(self.op[-1].weight,.25)
    def forward(self,x):
        return F.silu(x+self.op(x))

def stage(w,n):
    return nn.Sequential(*[Block(w) for _ in range(n)])
