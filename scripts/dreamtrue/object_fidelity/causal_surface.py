"""Learn visible-surface matches to the initial RGB image. No object labels at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

def up(x,k=2):
    return F.interpolate(x,scale_factor=k,mode='bilinear',align_corners=False)
def stack(*xs):
    return torch.cat(xs,1).contiguous(memory_format=torch.channels_last)
def pointgrid(h,w):
    y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    return torch.stack((2*(x+.5)/w-1,2*(y+.5)/h-1),0)[None]

class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(conv(3,32,5,2),conv(32,48,3,2),stage(48,2))
        self.mid=nn.Sequential(conv(48,80,3,2),stage(80,2))
        self.context=nn.Sequential(conv(80,128,3,2),stage(128,2))
        self.core=nn.Sequential(conv(80+128,96),stage(96,1))
        self.side=nn.Sequential(conv(10,32,5,2),conv(32,48,3,2),conv(48,64,3,2),stage(64,1))
        self.mix=nn.Sequential(conv(64+96+96,128),stage(128,2))
        self.query=nn.Conv2d(128,80,1)
        self.key=nn.Conv2d(96,80,1)
        self.reduce=nn.Sequential(conv(128+96+4,96),stage(96,2))
        self.flow=nn.Sequential(conv(96+48+48,80),stage(80,1),nn.Conv2d(80,32,1))
        self.pix=nn.Sequential(conv(32+4*22,64),stage(64,3),nn.Conv2d(64,4*8,1))
        self.register_buffer('coord',pointgrid(240,320))
        self.register_buffer('coarse',pointgrid(30,40).flatten(2).transpose(1,2))
        nn.init.normal_(self.pix[-1].weight,std=.01)
        nn.init.zeros_(self.pix[-1].bias)
    def forward(self,current,ref,arm,previous):
        # Independent along the batch axis. Only the previous generated frame enters as history.
        inputs=torch.cat([ref,current],0).contiguous(memory_format=torch.channels_last)
        s=self.stem((inputs-.5)*2)
        m=self.mid(s)
        features=self.core(stack(m,up(self.context(m))))
        reference,now=features.chunk(2)
        context=self.side(stack(previous,arm,ref-current))
        q=self.mix(stack(now,reference,context))
        key=F.normalize(self.key(reference).flatten(2).float(),dim=1)
        query=F.normalize(self.query(q).flatten(2).float(),dim=1)
        with torch.autocast('cuda',enabled=False):
            logit=query.transpose(1,2)@key*21.
            match=logit.softmax(-1)
            pos=(match@self.coarse).transpose(1,2).reshape(-1,2,30,40)
            peak=match.amax(-1).reshape(-1,1,30,40)
            entropy=(match*(1e-8+match).log()).sum(-1).reshape(-1,1,30,40)*.15
        memory=(match@reference.flatten(2).transpose(1,2)).transpose(1,2).reshape(-1,96,30,40)
        z=self.reduce(stack(q,memory,pos,peak,entropy))
        r,x=s.chunk(2)
        w=self.flow(stack(up(z),r,x)).float()
        # Per-4px residual refines the soft-argmax location near foreground boundaries.
        uv=up(pos,8)+.165*up(w[:,:2],4)
        mask_scores=up(w[:,2:5],4)
        vis,whole,observed=mask_scores.sigmoid().split(1,1)
        warped=F.grid_sample(ref,uv.permute(0,2,3,1),align_corners=False,padding_mode='border')
        conf=up(peak,8)
        px=F.pixel_unshuffle(stack(current,ref,previous,arm,warped,vis,whole,observed,conf,uv-self.coord),2)
        out=F.pixel_shuffle(self.pix(stack(px,up(w))).float(),2)
        delta=(current-ref).abs().mean(1,keepdim=True)
        a=out[:,3:4]+1.8-25*F.avg_pool2d(delta,5,1,2)
        # Use the reference only where it agrees; the predicted visibility can suppress cross-surface writes.
        b=out[:,4:5]-1.2
        taking=b.sigmoid()*vis*observed
        local=current+torch.sigmoid(a)*(ref-current)
        candidate=local+(warped-local)*taking
        y=candidate+.065*out[:,:3]+.14*whole*out[:,5:8]
        return y,(logit,uv,mask_scores,a,b,warped)

