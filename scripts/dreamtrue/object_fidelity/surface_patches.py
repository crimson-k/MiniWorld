"""Select native-resolution surface observations with the trained causal reader only."""
import os,torch,numpy as np
from torch.nn import functional as F
from pathlib import Path
from causal_surface import Surface
root=Path(os.environ['runroot'])
def reader():
    net=Surface().cuda().to(memory_format=torch.channels_last)
    state=torch.load(root/'surface_4800.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(state['model'])
    return net.eval().requires_grad_(False)
def corners(mask):
    w=F.relu(mask-.42)**2
    x=torch.arange(320,device=w.device,dtype=w.dtype)
    y=torch.arange(240,device=w.device,dtype=w.dtype)
    norm=w.sum((2,3)).clamp_min(.01)
    c=torch.cat([(w.sum(2)*x).sum(2)/norm,(w.sum(3)*y).sum(2)/norm],1).round().long()-64
    return torch.stack([c[:,0].clamp(0,192),c[:,1].clamp(0,112)],1)
def addr(c):
    i=torch.arange(128,device=c.device)
    a=torch.arange(len(c),device=c.device)
    return a[:,None,None],(c[:,1,None]+i)[:,:,None],(c[:,0,None]+i)[:,None,:]
def crop(image,c):
    return image.permute(0,2,3,1)[addr(c)].permute(0,3,1,2)
def texture(x):return x.clamp(0.,1.).mul(255).round().div_(255.)
@torch.no_grad()
def anchor(net,ref,arm0):
    with torch.autocast('cuda',torch.bfloat16):
        _,(_,_,m,_,_,_)=net(ref,ref,arm0,ref)
    prob=m.sigmoid()
    c=corners(prob[:,1:2])
    return texture(crop(torch.cat([ref,prob[:,:2]],1),c)),c

@torch.no_grad()
def patches(net,current,previous,arm,ref,initial):
    with torch.autocast('cuda',torch.bfloat16):
        base,(_,uv,m,log0,log1,_)=net(current,ref,arm,previous)
    prob=m.sigmoid()
    c=corners(prob[:,1:2])
    # Network flow rescaled from the screen into the initial native-resolution crop.
    uv=(uv+1)*uv.new_tensor([160.,120.])[None,:,None,None]-.5-initial[:,:,None,None]
    x=crop(torch.cat([current,previous,arm,base,prob,log0.sigmoid(),log1.sigmoid()],1),c)
    return texture(x),crop(uv,c),base,c
def batchval(x):
    return torch.from_numpy(x).cuda().permute(0,3,1,2).float().div(255.)

