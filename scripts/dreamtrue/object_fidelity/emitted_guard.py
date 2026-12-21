"""Learn to admit, retain and retrieve past miniworld output from latent evidence only.
Each score uses an emitted 48x15x20 latent, its predecessor and an immutable observed first image.
The deployment interface has no sample, frame id, annotations, 3D object asset or future video.
"""
import os,torch
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from net import conv,stage
from latent_reader import LatentReader
home=Path(os.environ['mem'])

def heatmaps():
    model=LatentReader().eval().requires_grad_(False)
    model.load_state_dict(torch.load(home/'reader.pt',map_location='cpu',weights_only=True)['net'])
    return model.to('cuda',memory_format=torch.channels_last)

def localize(model,x,b,c):
    with torch.autocast('cuda',torch.bfloat16):
        visible,full,sharp=model(x.float(),b.float(),c.float()).float().sigmoid().chunk(3,1)
    full=torch.maximum(visible,full)
    sharp=torch.minimum(visible,sharp)
    return F.avg_pool2d(torch.cat([visible,full,sharp],1),4)

class Steward(nn.Module):
    def __init__(self,w=60):
        super().__init__()
        self.rgb=nn.Sequential(conv(48,36,1),conv(36,40))
        self.mix=nn.Sequential(conv(123,w,1),stage(w,2))
        self.pool=nn.Sequential(nn.Linear(w*3+9,132),nn.SiLU(),nn.LayerNorm(132),nn.Dropout(.12))
        self.trust=nn.Linear(132,10)
        self.view=nn.Linear(132,5)
    def forward(self,x,prev,anchor,masks):
        # shared latent representation and comparison, no RGB reconstruction
        a,b,c=self.rgb(torch.cat((x,prev,anchor),0).contiguous(memory_format=torch.channels_last)).chunk(3,0)
        h=self.mix(torch.cat((a,a-b,a-c,masks),1)).float()
        vis,full,strong=masks.float().flatten(2).chunk(3,1)
        mass=full.sum(-1).clamp_min(.05)
        stats=torch.cat([mass.log()/4,vis.sum(-1)/mass,strong.sum(-1)/mass,
                         masks.amax((2,3)),(masks.square().flatten(2).sum(-1)/mass)],1)
        roi=(h.flatten(2)*full).sum(2)/mass
        texture=(h.flatten(2)*vis).sum(2)/vis.sum(-1).clamp_min(.05)
        context=self.pool(torch.cat((h.mean((2,3)),roi,texture,stats),1))
        q=self.trust(context).float()
        v=self.view(context).float()
        return q,F.normalize(v[:,:3],dim=1),v[:,3:]
def utility(logits):
    q=logits.sigmoid()
    # Primary quality, explicit reject prediction and utility of admitting a reliable update.
    return .42*q[:,0]+.32*q[:,8]+.26*q[:,9]
def load_steward():
    info=torch.load(home/'emitted_guard.pt',map_location='cpu',weights_only=True)
    net=Steward()
    net.load_state_dict(info['weights'])
    return net.eval().requires_grad_(False).to('cuda',memory_format=torch.channels_last),info['limits']
