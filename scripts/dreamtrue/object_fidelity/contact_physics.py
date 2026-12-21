"""Rigid hypotheses tied to estimated finger obstruction and the original command."""
from command_motion import CommandMotion,rigid_library,prev
from hand_response import commands,tracked
from read_visible_view import axes
from common import E
import torch,numpy as np
from torch import nn
from surface_patches import root

def response_motion(q,tr,delta):
    xf,opening=tracked(tr,q[:,:,6],delta)
    pad=xf[:,:,7:9,:,3]+xf[:,:,7:9,:,0]*.055
    center=pad.mean(2)@E[:,:3].T+E[:,3]
    turn=E[:,:3]@xf[:,:,6,:,:3]
    blocked=(delta[:,:,6:].mean(-1)*25.).clip(-.25,1.2)
    extra=np.stack([opening,blocked,30.*(delta[:,:,6]-delta[:,:,7]),50.*np.linalg.norm(delta[:,:,:6],axis=-1)],2)
    return np.concatenate([center,turn.reshape(len(q),2,9),q[:,:,6:7],extra],2).astype('f')
def contact_candidates(a):
    # Closing command and predicted blocked-jaw contact are distinct possibilities.
    raw=rigid_library(a[...,:13])
    blocked=rigid_library(torch.cat([a[...,:12],1.-a[...,14:15]],-1))
    return torch.cat([raw,blocked],2)

class ContactMotion(CommandMotion):
    def __init__(self):
        super().__init__(True)
        self.program[0]=nn.Linear(2*(13+13+13+3+3+1)+24*9+8+160+3,256)
        self.output[-1]=nn.Linear(256,25+3+6+4)
    @torch.no_grad()
    def initialize(self):
        state=torch.load(root/'motion_first_5100.pt',map_location='cpu',weights_only=False)
        saved=state['weights']
        current=self.state_dict()
        for k,v in current.items():
            u=saved[k]
            if k=='program.0.weight':
                v.zero_()
                v[:,:200]=u[:,:200]
                v[:,-163:]=u[:,-163:]
            elif k.startswith('output.2.'):
                v[:13]=u[:13]
                v[13:25]=u[1:13]
                v[25:]=u[13:]
                if k.endswith('bias'):v[13:25]-=1.5
            else:v.copy_(u)
        self.photo.requires_grad_(False).eval()
        self.refpoint.requires_grad_(False).eval()
        return set(state['keys'])
    def forward(self,f,base,a,bank=None):
        b,t=a.shape[:2]
        v,p0=self.origin(f,base)
        with torch.autocast('cuda',enabled=False):
            if bank is None:bank=contact_candidates(a)
            state=a[...,13:]
            a=a[...,:13]
            spin=bank[...,3:].view(b,t,24,3,3)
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
        h=self.program(torch.cat([channels.flatten(2),hyp.flatten(2),state.flatten(2),v[:,None].expand(-1,t,-1),p0.detach()[:,None].expand(-1,t,-1)*3.],-1))
        temporal=self.state(h)[0]
        o=self.output(torch.cat([h,temporal],2)).float()
        logits,offset,delta,events=o.split([25,3,6,4],-1)
        with torch.autocast('cuda',enabled=False):
            priors=torch.cat([p0[:,None,None,:].expand(-1,t,1,-1),approx],2)
            turns=torch.cat([self.eye.expand(b,t,1,3,3),spin],2)
            w=logits.softmax(-1)
            pos=(priors*w[...,None]).sum(2)+.054*offset
            R=(turns*w[...,None,None]).sum(2)
            R=axes(R[:,:,:,:2].transpose(-1,-2).flatten(2)+delta*.34)
            if self.training:self.aux=priors,turns,logits,events
        return pos,R,p0,events[:,:,0]

