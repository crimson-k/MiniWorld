"""Single-reference appearance volume and semantic correspondence for a rigid foreground.
Input contains only the predicted image, first RGB evidence, and robot-command features.
The dictionary, when used, is a parameter matrix, without reference to any other episode.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from common import E
def cat(*args):return torch.cat(args,1)
def chw(x):return x.permute(0,3,1,2)
def hwc(x):return x.permute(0,2,3,1)
def lift(a,b):return nn.Sequential(nn.Conv2d(a,4*b,1),nn.PixelShuffle(2),stage(b,1))
def reduce(c,w):return nn.Sequential(nn.PixelUnshuffle(2),conv(c*4,w,1),stage(w,2))
def project(im,uv,mode='bilinear'):
    return F.grid_sample(im,uv,mode=mode,padding_mode='zeros',align_corners=False)
def avg(x,k=5):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def gradients(x):return x-avg(x)
class SurfaceAttention(nn.Module):
    def __init__(self,n,dictionary):
        super().__init__()
        self.n=n
        self.bank=nn.Parameter(torch.randn(1,128,n)*.2)if dictionary else None
        self.qr=nn.LayerNorm(n)
        self.norm=nn.LayerNorm(n)
        self.q=nn.Linear(n,n,bias=False); self.kv=nn.Linear(n,2*n,bias=False)
        self.out=nn.Linear(n,n)
        self.ff=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,3*n),nn.GELU(),nn.Linear(3*n,n))
    def forward(self,x,source):
        b,c,h,w=x.shape
        a=x.flatten(2).transpose(1,2); p=source.flatten(2).transpose(1,2)
        if self.bank is not None:p=torch.cat([p,self.bank.expand(b,-1,-1)],1)
        q=self.q(self.qr(a));k,v=self.kv(self.norm(p)).chunk(2,-1)
        def split(r):return r.view(b,-1,4,c//4).transpose(1,2)
        r=F.scaled_dot_product_attention(split(q),split(k),split(v)).transpose(1,2).reshape(b,h*w,c)
        y=a+self.out(r)
        return (y+self.ff(y)).transpose(1,2).reshape(b,c,h,w)
class Appearance(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        t=torch.arange(128,dtype=torch.float)
        self.register_buffer('grid',torch.stack(torch.broadcast_tensors(t[None,:],t[:,None]),2)[None],persistent=False)
        self.register_buffer('k',torch.tensor([160.,120.]),persistent=False)
        self.register_buffer('axis',torch.tensor(E[:,2].copy()),persistent=False)
        self.register_buffer('hp',torch.tensor([.0,.009,.023,.043,.069,.105]),persistent=False)
        self.register_buffer('depth',torch.tensor([-.102,-.073,-.049,-.030,-.014,.0,.025]),persistent=False)
        self.image=reduce(27+2+2+3,64)
        self.vol=reduce(14*4,64)
        self.seed=reduce(5+2+3,64)
        self.down2=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.quarter=nn.Sequential(conv(96,144,3,2),stage(144,2))
        self.position=nn.Sequential(nn.Linear(16,192),nn.SiLU(),nn.Linear(192,144))
        self.blocks=nn.ModuleList([SurfaceAttention(144,kind=='bank')for _ in range(2)])
        self.hi=lift(144,96)
        self.lo=lift(192,64)
        self.ps=nn.Sequential(conv(128,112,1),stage(112,2),nn.Conv2d(112,4*19,3,padding=1),nn.PixelShuffle(2))
        self.paint=nn.Sequential(conv(128+64+4*17,96,1),stage(96,4),nn.Conv2d(96,4*11,3,padding=1),nn.PixelShuffle(2))
        self.ps[-2].weight.data.mul_(.16);self.ps[-2].bias.data.zero_()
        self.paint[-2].weight.data.mul_(.09);self.paint[-2].bias.data.zero_()
    def reference(self,ref,top,origin,pose,hint):
        with torch.autocast('cuda',enabled=False):
            b=len(ref)
            p,q,r,u=pose.split((3,3,9,1),1)
            R=r.reshape(b,3,3)
            ray=(self.grid+origin[:,None,None]-self.k)/358.64218
            ray=hwc(cat(chw(ray),torch.ones_like(ref[:,:1])))
            normal=R@self.axis
            num=(p*normal).sum(1)
            den=(ray*normal[:,None,None]).sum(3)
            den=torch.where(den<0,den.clamp_max(-.09),den.clamp_min(.09))
            d=(num[:,None]+self.hp)[:,:,None,None]/den[:,None]
            depth=p[:,2,None,None,None]
            front=depth+self.depth[None,:,None,None]
            depths=torch.cat([depth+(d-depth).clamp(-.15,.15),front.expand(-1,-1,128,128)],1)
            rel=ray[:,None]*depths[:,:,:,:,None]-p[:,None,None,None]
            old=(rel.flatten(1,3)@R).view_as(rel)+q[:,None,None,None]
            raster=old[...,:2]/old[...,2:].clamp_min(.14)*358.64218+self.k-top[:,None,None,None]
            uv=torch.cat([raster,hint[:,None]],1)
            grid=(uv+.5)/64.-1.
            pack=project(cat(ref[:,:3],ref[:,4:]),grid.flatten(1,2))
            # Do not import the background of the first frame into newly revealed object surfaces.
            volume=pack.view(b,4,14,128,128)
            evidence=torch.cat([(2.*volume[:,:3]-1.)*volume[:,3:4],volume[:,3:4]],1).flatten(1,2)
        return grid,evidence
    def forward(self,patch,flow,origin,pose,ref,top):
        init=patch[:,:3]
        pred=patch[:,3:5].clamp(.001,.999)
        grid,evidence=self.reference(ref,top,origin,pose,flow)
        pos=chw((self.grid+.5)/64.-1.).expand(len(init),-1,-1,-1)
        l=self.image(cat(2*patch-1,pos,chw((flow-63.5)/64.).clamp(-2,2),gradients(init)*6.))+self.vol(evidence)
        m=self.down2(l)
        w=self.quarter(m)+self.position(pose.clamp(-3.,3.))[:,:,None,None]
        source=self.seed(cat(2*ref-1,pos,6.*gradients(ref[:,:3])))
        k=self.quarter(self.down2(source))
        for block in self.blocks:w=block(w,k)
        h=cat(l,self.lo(cat(m,self.hi(w))))
        raw=self.ps(h).float()
        # Blend sampling *coordinates*, not a mixture of blurred RGB values.
        plane=(grid*raw[:,:14].softmax(1)[...,None]).sum(1)
        target=plane+.1171875*hwc(raw[:,14:16].tanh())
        warped=project(cat(ref[:,:3],ref[:,4:]),target,'bicubic').clamp(0.,1.)
        refs=project(source,target[:,1::2,1::2].contiguous())
        visible=pred.logit()+raw[:,16:18]
        conf=raw[:,18:]
        peer=cat(init,warped,gradients(warped[:,:3])*6.,patch[:,16:19],visible.sigmoid(),conf.sigmoid(),patch[:,11:12])
        guide=cat(h,refs,F.pixel_unshuffle(peer,2))
        y=self.paint(guide).float()
        colour=warped[:,:3]+.085*y[:,:3]
        delta=.061*y[:,3:6]
        estimate=visible.sigmoid()
        mix=(y[:,6:7]-.95).sigmoid()*estimate[:,:1]*conf.sigmoid()*warped[:,3:]
        # The learned support comes from predictions only. Use an edge taper at the patch boundary.
        window=((1.-pos.abs().amax(1,keepdim=True))*6.).clamp(0.,1.)
        has=F.max_pool2d(estimate[:,1:],15,1,7)
        soft=window*(.045+.955*has)
        base=init+soft*(delta+.042*y[:,7:10]*patch[:,11:12])
        result=base+window*mix*(colour-base)
        return result,visible,target,conf,warped,mix,colour

