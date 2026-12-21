"""Estimate the orientation of a currently visible object, never predict a future trajectory."""
import torch
from torch import nn
import torch.nn.functional as F
from net import conv,stage

def axes(z):
    a,b=z.chunk(2,-1)
    a=F.normalize(a,dim=-1)
    b=F.normalize(b-(a*b).sum(-1,True)*a,dim=-1)
    return torch.stack((a,b,torch.cross(a,b,dim=-1)),-1)
def xy(x):return x[...,:2]/x[...,2:].clamp_min(.14)*358.64218+x.new_tensor([160.,120.])
def unproject(p,z):return torch.cat([(p-p.new_tensor([160.,120.]))*(z/358.64218),z],-1)

class ViewReader(nn.Module):
    def __init__(self,with_arm=True):
        super().__init__()
        self.with_arm=with_arm
        # Patches emitted by the frozen visible-surface reader and first-image anchor.
        self.encoder=nn.Sequential(conv(18,48,5,2),stage(48,1),conv(48,80,3,2),stage(80,2),
                       conv(80,112,3,2),stage(112,2),conv(112,128,3,2),stage(128,1),nn.Flatten(),
                       nn.Linear(2048,192),nn.SiLU())
        self.anchor=nn.Sequential(conv(5,32,5,2),stage(32,1),conv(32,48,3,2),stage(48,1),
                       conv(48,80,3,2),stage(80,2),conv(80,80,3,2),stage(80,1),nn.Flatten(),
                       nn.Linear(1280,128),nn.SiLU())
        self.obs=nn.Sequential(nn.Linear(192+128+12+30,224),nn.LayerNorm(224),nn.SiLU())
        self.encoder_t=nn.GRU(224,224,batch_first=True,num_layers=2)
        self.view=nn.Sequential(nn.Linear(224+224,256),nn.SiLU(),nn.Linear(256,10))
        self.ref=nn.Sequential(nn.Linear(128+5,128),nn.SiLU(),nn.Linear(128,3))
        self.register_buffer('world',torch.tensor([1.,0.,0.,0.,1.,0.]))
        self.register_buffer('centroid',torch.arange(64)*2+.5)
        def initialize(l):
            nn.init.normal_(l.weight,std=.002);nn.init.zeros_(l.bias)
        initialize(self.view[-1]);initialize(self.ref[-1])
    def locate(self,x):
        m=x.float().square()
        n=m.sum((-2,-1)).clamp_min(1.)
        return torch.stack(((m.sum(-2)*self.centroid).sum(-1)/n,(m.sum(-1)*self.centroid).sum(-1)/n,n.sqrt()),-1)
    def observations(self,x,f,top,base,arm):
        # All images at or before the current timestamp. No task or object ID.
        b,t=x.shape[:2]
        a=self.anchor((f*2-1).contiguous(memory_format=torch.channels_last))
        h=self.encoder((x.flatten(0,1)*2-1).contiguous(memory_format=torch.channels_last)).view(b,t,-1)
        loc=self.locate(x[:,:,14]);ref=self.locate(f[:,4])
        p=loc[...,:2]+top; p0=ref[:,:2]+base
        features=torch.cat([loc/64,ref[:,None].expand(-1,t,-1)/64,top/128,
                    base[:,None].expand(-1,t,-1)/128,(p-p0[:,None])/64],-1)
        av=(xy(arm[...,:3])-p[:,:,None,:])/64.
        pose=torch.cat([arm,av],-1).flatten(2)
        if not self.with_arm:pose=pose*0.
        z=self.obs(torch.cat([h,a[:,None].expand(-1,t,-1),features,pose],-1))
        context=self.encoder_t(z)[0]
        return torch.cat([z,context],-1),a,ref,p0,p
    def forward(self,x,f,top,base,arm):
        hidden,a,ref,p0,p=self.observations(x,f,top,base,arm)
        update=self.view(hidden).float()
        seed=self.ref(torch.cat([a,ref/64,base/128],-1)).float()
        center=unproject(p+update[:,:,:2]*15.,.731+.12*update[:,:,2:3])
        first=unproject(p0+seed[:,:2]*15.,.731+.12*seed[:,2:3])
        orient=axes(self.world+update[:,:,3:9])
        return center,orient,first,update[:,:,9]

