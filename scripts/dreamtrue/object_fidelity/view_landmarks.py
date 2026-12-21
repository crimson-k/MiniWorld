"""Fit object-camera orientation using virtual 2-D landmarks and image-supported wrist rotation hypotheses."""
import torch
from torch import nn
from torch.nn import functional as F
from read_visible_view import ViewReader,xy,axes,unproject

def candidates(arm):
    # The most recent closing rotation is a proposal, not a rule that the object moved.
    n,t=arm.shape[:2]
    A=arm[:,:,:,3:12].float().reshape(n,t,2,3,3)
    g=arm[:,:,:,12]
    when=torch.arange(t,device=arm.device)[None,:,None]
    def latest(mask):return torch.where(mask,when,0).cummax(dim=1).values
    def index(v,ix):
        return torch.gather(v,1,ix[...,None,None].expand(-1,-1,-1,3,3))
    with torch.autocast('cuda',enabled=False):
        recent=latest(g>=.58)
        prev=index(A,recent)
        held=A@prev.transpose(-1,-2)
        frozen=index(held,latest(g<.58))
        poses=torch.cat([held,frozen],2)
    return poses

def landmarks(pos,orient):
    # Six camera-basis points, 4 centimetres on either side of the centre in the initial view.
    points=torch.cat([orient.transpose(-1,-2),-orient.transpose(-1,-2)],2)
    return (xy(pos[:,:,None]+.04*points)-xy(pos)[:,:,None])/25.

class LandmarkReader(ViewReader):
    def __init__(self,kinematic=True):
        super().__init__(True)
        self.kinematic=kinematic
        self.view=nn.Sequential(nn.Linear(448,256),nn.SiLU(),nn.Linear(256,16))
        self.pose=nn.Sequential(nn.Linear(448+12+36,256),nn.SiLU(),nn.Linear(256,6+6))
        nn.init.normal_(self.pose[-1].weight,std=.003)
        nn.init.zeros_(self.pose[-1].bias)
        self.register_buffer('identity',torch.eye(3))
        self.aux=None
    def forward(self,x,f,top,base,arm):
        hidden,a,ref,p0,p=self.observations(x,f,top,base,arm[:,:,:,:13])
        params=self.view(hidden).float()
        uv=params[...,4:]
        seed=self.ref(torch.cat([a,ref/64,base/128],-1)).float()
        center=unproject(p+params[:,:,:2]*15.,.731+.12*params[:,:,2:3])
        first=unproject(p0+seed[:,:2]*15.,.731+.12*seed[:,2:3])
        if arm.size(3)==13:bank=candidates(arm)
        else:bank=arm[:,:,:,13:].reshape(*x.shape[:2],4,3,3)
        if not self.kinematic:bank=self.identity.expand_as(bank)
        logits=self.pose(torch.cat([hidden,uv,bank.flatten(2)],-1)).float()
        learned=axes(self.world+logits[:,:,6:])
        library=torch.cat([self.identity.expand_as(learned).unsqueeze(2),bank,learned.unsqueeze(2)],2)
        gate=logits[:,:,:6]
        mix=(library*gate.softmax(-1)[...,None,None]).sum(2)
        rotation=axes(mix[:,:,:,:2].transpose(-1,-2).flatten(2))
        if self.training:self.aux=uv.view(*x.shape[:2],6,2),gate,library
        return center,rotation,first,params[:,:,3]

