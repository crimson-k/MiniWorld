"""Causal, asset-free alignment of the observed initial surface in native 128px contexts."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from causal_surface import pointgrid,up,stack

def warp(v,p):
    return F.grid_sample(v.float(),p.permute(0,2,3,1),mode='bilinear',padding_mode='border',align_corners=False)
def down(x,k):
    return F.avg_pool2d(x,k,k)
@torch.no_grad()
def robust(rough,w,grid):
    # IRLS on predicted visible points only. A weak unit-transform prior stabilizes occluded scenes.
    with torch.autocast('cuda',enabled=False):
        dev=w.device
        q=grid[:,:,1::3,1::3].flatten(2).transpose(1,2)
        x=F.pad(q,[0,1],value=1.).expand(len(w),-1,-1)
        y=rough[:,:,1::3,1::3].flatten(2).transpose(1,2)
        confidence=w[:,:,1::3,1::3].flatten(2).transpose(1,2).square()
        reg=torch.diag(torch.tensor([.66,.66,.30],device=dev))[None]
        prior=reg[:,:,:2]
        wt=confidence
        for s in (.24,.09,.045):
            wx=(x*wt).transpose(1,2)
            A=wx@x+reg
            theta=torch.linalg.solve_ex(A,wx@y+prior)[0]
            err=(x@theta-y).square().sum(2,keepdim=True)
            wt=confidence/torch.sqrt(1+err/s**2)
        init=(theta[:,:2].transpose(1,2)@grid.flatten(2)+theta[:,2,:,None])
        return init.reshape(-1,2,128,128)

class MatchingBlock(nn.Module):
    def __init__(self,c,channels):
        super().__init__()
        self.match=nn.Sequential(conv(c*4+4,channels),stage(channels,2),
            nn.Conv2d(channels,3,3,padding=1))
        nn.init.normal_(self.match[-1].weight,std=.001)
        nn.init.zeros_(self.match[-1].bias)
    def forward(self,obs,src,geo,prior,xy,step):
        other=warp(src,xy)
        inputs=stack(obs,other,obs-other,geo,prior-xy,xy)
        z=self.match(inputs).float()
        return xy+step*z[:,:2].tanh(),z[:,2:]

class Align(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('grid',pointgrid(128,128))
        self.first=nn.Sequential(conv(5,32,5,2),stage(32,1))
        self.second=nn.Sequential(conv(32,48,3,2),stage(48,1))
        self.third=nn.Sequential(conv(48,64,3,2),stage(64,2))
        self.guide0=nn.Sequential(conv(18,32,5,2),stage(32,1))
        self.guide1=conv(32,48,3,2);self.guide2=conv(48,64,3,2)
        self.fine=MatchingBlock(32,48)
        self.mid=MatchingBlock(48,80)
        self.coarse=MatchingBlock(64,96)
        self.restore=nn.Sequential(conv(32+32+32+4*29,96),stage(96,4),nn.Conv2d(96,32,1),nn.PixelShuffle(2))
        nn.init.normal_(self.restore[-2].weight,std=.005)
        nn.init.zeros_(self.restore[-2].bias)
    def forward(self,x,ref,rough):
        # x = generated BGR, previous BGR, arm render, first-stage reconstruction, 5 mask/gating maps.
        cur=x[:,:3];base=x[:,10:13];seen=x[:,13:14];cover=x[:,14:15];observed=x[:,15:16]
        p0=(rough+.5)/64.-1
        rigid=robust(p0,observed*seen,self.grid)
        f=stack(cur,seen,cover)
        a=self.first(torch.cat([f,ref],0).contiguous(memory_format=torch.channels_last))
        b=self.second(a)
        c=self.third(b)
        g=self.guide0(x);j=self.guide1(g);k=self.guide2(j)
        p1,t1=self.coarse(*c.chunk(2),k,down(p0,8),down(rigid,8),.23)
        p2,t2=self.mid(*b.chunk(2),j,down(p0,4),up(p1),.095)
        p3,t3=self.fine(*a.chunk(2),g,down(p0,2),up(p2),.046)
        # Upsample only learned offsets to retain the rigid transform near borders.
        pos=rigid+up(p3-down(rigid,2))
        memory=warp(ref,pos)
        trust=up(t3)
        planes=stack(x,memory,trust,pos-rigid,memory[:,:3]-cur)
        left,right=a.chunk(2)
        out=self.restore(stack(g,left,warp(right,p3),F.pixel_unshuffle(planes,2))).float()
        support=F.max_pool2d(cover,9,1,4)
        paste=out[:,3:4]-1.4
        reliability=paste.sigmoid()*memory[:,3:4]*seen*trust.sigmoid()
        patch=base+reliability*(memory[:,:3]-base)
        high=out[:,4:7]-F.avg_pool2d(out[:,4:7],5,1,2)
        pred=patch+support*(.073*out[:,:3]+.042*high)
        return pred,(rigid,pos,p1,p2,t1,t2,trust,paste,memory)

