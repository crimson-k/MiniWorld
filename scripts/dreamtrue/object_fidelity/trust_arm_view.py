"""A learned observer for occasional vision failures and intermittent rigid attachment.
Predictions at time t use command history and the currently decoded image only.
"""
import torch
from torch import nn
from read_visible_view import xy,unproject,axes
from command_motion import prev
from register_forecast import fix
def anchor(p,a):
    return p[...,0:3]+(p[...,6:15].reshape(*p.shape[:-1],3,3)@(a-p[...,3:6]).unsqueeze(-1)).squeeze(-1)
def flatrot(p):return p[...,6:15].view(*p.shape[:-1],3,3)
def pose9(p):
    t=p[...,:3]
    return torch.cat([xy(t),t[...,2:3]*310.,p[...,6:15]*24.],-1)
def raw(l):return torch.cat(l,-1)
def rotations(a):
    x=a[...,3:12]
    return x.reshape(*x.shape[:-1],3,3)
def from_arm(p,arm):
    b,t,_=p.shape
    a,before=arm,prev(arm,1)
    shift=rotations(a)@rotations(before).transpose(-1,-2)
    delta=prev(p,1)[...,None,:3]-before[...,:3]
    carried=(shift@delta.unsqueeze(-1)).squeeze(-1)+a[...,:3]
    orient=shift@flatrot(prev(p,1)).unsqueeze(-3)
    return torch.cat([carried,p[:,:,None,3:6].expand(-1,-1,2,-1),orient.flatten(-2),p[:,:,None,15:16].expand(-1,-1,2,-1)],-1)
def inputs(p,view,arm,quality):
    b,t,_=p.shape
    hand=from_arm(view,arm)
    before=prev(view,1)
    choices=torch.cat([view.unsqueeze(2),p.unsqueeze(2),before.unsqueeze(2),hand],dim=2)
    near=(view[:,:,:3].unsqueeze(2)-arm[...,:3])
    near0=p[:,:,3:6].unsqueeze(2)-arm[...,:3]
    obj=pose9(view)
    shift=pose9(choices)-obj.unsqueeze(2)
    rel=lambda u:(u.unsqueeze(-2)@rotations(arm))[...,0,:]
    factors=raw([arm,prev(arm,1),near*8,rel(near)*12,rel(near0)*7,(torch.linalg.norm(near,dim=-1,keepdim=True)*18.).clamp(0,4)]).flatten(2)
    current=raw([view,p,quality,factors,(shift[:,:,1:]/4.).clamp(-5.,5.).flatten(2),((obj-prev(obj,3))/6.).clamp(-4.,4.),((pose9(p)-prev(pose9(p),3))/6.).clamp(-4.,4.)])
    return choices,current
class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(16*2+2+44*2+4*12+24,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128))
        self.tag=nn.GRU(128,128,2,dropout=.13,batch_first=True)
        self.predict=nn.Sequential(nn.Linear(256,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,18))
        with torch.no_grad():
            last=self.predict[-1];last.bias.zero_();last.weight.mul_(.04)
            last.bias[:5].copy_(torch.tensor([2.,1.,0.,-.5,-.5]))
            last.bias[5:10].copy_(torch.tensor([1.,2.,0.,-.5,-.5]))
    def forward(self,p,view,arm,quality):
        paths,x=inputs(p,view,arm,quality)
        h=self.encode(x)
        contextual=self.tag(h)[0]
        out=self.predict(raw([h,contextual])).float()
        wp,wr,local,s=out.split([5,5,6,2],-1)
        dp=wp.softmax(-1);dr=wr.softmax(-1)
        t=(dp[...,None]*paths[...,:3]).sum(2)
        r=(dr[...,None,None]*flatrot(paths)).sum(2)
        rot=axes(r[...,:2].transpose(-1,-2).flatten(-2))
        init=raw([t,view[...,3:6],rot.flatten(-2),view[...,15:16]])
        delta=local*local.new_tensor([1.35,1.35,.25,.018,.018,.018])
        result=fix(init.flatten(0,1),delta.flatten(0,1)).reshape_as(view)
        return result,s,dp,dr

