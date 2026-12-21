"""Combine a command-predicted object transform with current image evidence. Causal at all times."""
import torch
from torch import nn
from torch.nn import functional as F
from read_visible_view import xy,unproject,axes
from view_landmarks import landmarks
from net import conv,stage
from command_motion import prev

class ObjectObserver(nn.Module):
    def __init__(self,align=True):
        super().__init__()
        self.align=align
        self.frame=nn.Sequential(conv(18+6,48,5,2),stage(48,2),conv(48,72,3,2),stage(72,2),
                 conv(72,96,3,2),stage(96,2),conv(96,128,3,2),stage(128,1),
                 nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(1152,192),nn.LayerNorm(192),nn.SiLU())
        self.input=nn.Sequential(nn.Linear(369,224),nn.LayerNorm(224),nn.SiLU(),nn.Linear(224,192))
        self.fuse=nn.GRU(192,192,2,batch_first=True)
        self.head=nn.Sequential(nn.Linear(384,256),nn.SiLU(),nn.Linear(256,3+3+6+1))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight,std=.002)
        self.register_buffer('pix',torch.arange(64,dtype=torch.float)*2+.5)
        self.register_buffer('unit',torch.eye(3))
        self.aux=None
    def forward(self,x,top,arm,cmd,cam):
        # cmd and cam are independently predicted [3,3,9,1]; no measured objects.
        t,b=x.shape[1],x.shape[0]
        u=cmd[...,:3]
        first=cmd[...,3:6]
        R=cmd[...,6:15].reshape(b,t,3,3)
        v=cam[...,:3]
        Rv=cam[...,6:15].reshape(b,t,3,3)
        uq,vq=xy(u),xy(v)
        p=uq-top;s=vq-top
        m=x[:,:,14].square()
        w=m.sum((-2,-1)).clamp_min(.1)
        a=(m.sum(2)*self.pix).sum(-1)/w
        e=(m.sum(3)*self.pix).sum(-1)/w
        center=torch.stack([a,e],-1)
        def coords(z):
            gx=(self.pix[None,None,:]-z[...,:1])/24
            gy=(self.pix[None,None,:]-z[...,1:])/24
            gx,gy=torch.broadcast_tensors(gx[:,:,None,:],gy[:,:,:,None])
            return torch.stack([gx.clamp(-2,2),gy.clamp(-2,2),torch.exp(-(gx*gx+gy*gy)*2.)],2)
        if self.align:z=torch.cat([coords(p),coords(s)],2)
        else:z=x.new_zeros(b,t,6,64,64)
        images=torch.cat([2.*x-1.,z],dim=2)
        enc=self.frame(images.flatten(0,1).contiguous(memory_format=torch.channels_last)).view(b,t,-1)
        def local(a):
            screen=(xy(arm[...,:3])-xy(a)[:,:,None])/80.
            offset=(arm[...,:3]-a[:,:,None])*7
            return torch.cat([offset,screen],-1).flatten(2)
        def cv(a):return (a-prev(a,1))
        packed=torch.cat([cmd,cam,(p-s)/12.,(p-center)/12.,(s-center)/12.,(p-64)/32.,(s-64)/32.,
             top/128.,w.sqrt()[:,:,None]/35.,cv(u)*35.,cv(v)*35.,cv(cmd[:,:,6:15])*2.,cv(cam[:,:,6:15])*2.,
             (u-v)*45.,(R-Rv).flatten(2),landmarks(u,R).flatten(2),landmarks(v,Rv).flatten(2),arm.flatten(2),
             cv(arm).flatten(2)*5.,local(v),local(u)],2)
        y=self.input(torch.cat([enc,packed],-1))
        h=self.fuse(y)[0]
        r=self.head(torch.cat([y,h],2)).float()
        a=r[:,:,:3]+r.new_tensor([-.1,-1.6,-2.1])
        g=a.sigmoid()
        pos=unproject(uq+(vq-uq)*g[:,:,:1]+6.*r[:,:,3:5],u[:,:,2:]+(v[:,:,2:]-u[:,:,2:])*g[:,:,1:2]+.010*r[:,:,5:6])
        mix=R+(Rv-R)*g[:,:,2:3,None]
        angle=axes(mix[:,:,:,:2].transpose(-1,-2).flatten(2)+r[:,:,6:12]*.14)
        if self.training:self.aux=(a,u,R,v,Rv)
        return pos,angle,first[:,0],r[:,:,12]

