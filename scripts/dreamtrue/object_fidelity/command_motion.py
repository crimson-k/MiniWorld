"""Causal rigid-motion predictor. Inputs are the observed frame at t=0 and commanded FK.
There is no scene ID, future RGB, measured state, trajectory length feature or teacher forcing.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from read_visible_view import axes,xy,unproject
from common import E

def rigid_library(a):
    # Construct alternative motions assuming coupling to each wrist at several closing widths.
    # a [B,T,2,13]: commanded fingertip-frame origin, orientation, and opening.
    pos=a[...,:3]
    R=a[...,3:12].reshape(*pos.shape[:-1],3,3)
    jaw=a[...,12]
    now=torch.arange(a.size(1),device=a.device)[None,:,None,None]
    width=jaw.new_tensor([.92,.65,.32])
    wide=jaw[...,None]>=width
    entered=torch.where(wide,now,0).cummax(1).values
    retained=torch.where(~wide,now,0).cummax(1).values
    def lookup(v,ids):
        b,t=ids.shape[:2]
        j=ids.flatten(2)
        z=v.flatten(2,3)
        return z.gather(1,j[...,None].expand(-1,-1,-1,v.size(-1))).view(b,t,2,3,-1)
    arms=a[...,:12].unsqueeze(3).expand(-1,-1,-1,3,-1)
    anchor=lookup(arms,entered)
    ref=anchor[...,3:].reshape(*anchor.shape[:-1],3,3)
    spin=R[:,:,:,None]@ref.transpose(-1,-2)
    shift=pos[:,:,:,None]-(spin@anchor[...,:3,None]).squeeze(-1)
    motion=torch.cat([shift,spin.flatten(-2)],-1)
    after=lookup(motion,retained)
    return torch.cat([motion.flatten(2,3),after.flatten(2,3)],2)
def prev(x,i):
    return torch.cat([x[:,:1].expand(-1,i,*x.shape[2:]),x[:,:-i]],1)[:,:x.size(1)]

class CommandMotion(nn.Module):
    """Position the object and its six orientation landmarks in the camera at every command."""
    def __init__(self,rigid=True):
        super().__init__()
        self.rigid=rigid
        self.photo=nn.Sequential(conv(5,48,5,2),stage(48,2),conv(48,64,3,2),stage(64,2),
            conv(64,96,3,2),stage(96,2),conv(96,112,3,2),stage(112,1),nn.Flatten(),
            nn.Linear(112*16,160),nn.LayerNorm(160),nn.SiLU())
        self.refpoint=nn.Sequential(nn.Linear(165,128),nn.SiLU(),nn.Linear(128,3))
        self.register_buffer('pixels',torch.arange(64)*2.+.5)
        self.register_buffer('eye',torch.eye(3))
        self.register_buffer('column',torch.as_tensor(E[:,2].copy(),dtype=torch.float))
        self.plane=.74+float(E[:,3]@E[:,2])
        self.program=nn.Sequential(nn.Linear(2*(13+13+13+3+3+1)+12*9+160+3,256),nn.LayerNorm(256),nn.SiLU(),
                                   nn.Linear(256,224),nn.LayerNorm(224))
        self.state=nn.GRU(224,224,2,batch_first=True)
        self.output=nn.Sequential(nn.Linear(448,256),nn.SiLU(),nn.Linear(256,13+3+6+4))
        for m in (self.output[-1],self.refpoint[-1]):
            nn.init.normal_(m.weight,std=.002)
            nn.init.zeros_(m.bias)
        self.aux=None

    def origin(self,f,base):
        v=self.photo((2.*f-1.).contiguous(memory_format=torch.channels_last))
        mask=f[:,4].square()
        total=mask.sum((1,2)).clamp_min(1.)
        u=(mask.sum(1)*self.pixels).sum(1)/total
        w=(mask.sum(2)*self.pixels).sum(1)/total
        mu=torch.stack([u,w,total.sqrt()],1)
        h=self.refpoint(torch.cat([v,mu/64.,base/128.],1)).float()
        p=mu[:,:2]+base+h[:,:2]*16.
        ray=unproject(p,torch.ones_like(p[:,:1]))
        d=(self.plane/(ray*self.column).sum(-1,True).clamp(max=-.05)).clamp(.35,1.4)
        z=d+h[:,2:]*.065
        return v,ray*z

    def forward(self,f,base,a,bank=None):
        b,t=a.shape[:2]
        v,p0=self.origin(f,base)
        with torch.autocast('cuda',enabled=False):
            if bank is None:bank=rigid_library(a)
            spin=bank[...,3:].view(b,t,12,3,3)
            if not self.rigid:spin=self.eye.expand_as(spin)
            shift=bank[...,:3]*float(self.rigid)
            approx=(spin@p0.detach()[:,None,None,:,None]).squeeze(-1)+shift
            difference=approx-p0.detach()[:,None,None]
            hyp=torch.cat([difference*6.,(spin-self.eye)[...,:2].flatten(-2)],-1)
            cmd=a.float()
            near=p0.detach()[:,None,None]-cmd[...,:3]
            local=(cmd[...,3:12].view(b,t,2,3,3).transpose(-1,-2)@near[...,None])[...,0]
            speed=(cmd-prev(cmd,1))*18
            drift=(cmd-prev(cmd,6))*4
            channels=torch.cat([cmd,speed,drift,near*6.,local*8.,near.norm(dim=-1,keepdim=True)*8.],-1)
        h=self.program(torch.cat([channels.flatten(2),hyp.flatten(2),v[:,None].expand(-1,t,-1),p0.detach()[:,None].expand(-1,t,-1)*3.],-1))
        temporal=self.state(h)[0]
        o=self.output(torch.cat([h,temporal],2)).float()
        logits,offset,delta,events=o.split([13,3,6,4],-1)
        with torch.autocast('cuda',enabled=False):
            priors=torch.cat([p0[:,None,None,:].expand(-1,t,1,-1),approx],2)
            turns=torch.cat([self.eye.expand(b,t,1,3,3),spin],2)
            w=logits.softmax(-1)
            pos=(priors*w[...,None]).sum(2)+.054*offset
            R=(turns*w[...,None,None]).sum(2)
            R=axes(R[:,:,:,:2].transpose(-1,-2).flatten(2)+delta*.34)
            if self.training:self.aux=priors,turns,logits,events
        return pos,R,p0,events[:,:,0]

