"""Object surface predictor. All coordinates supplied by this module are estimates."""
import torch
from torch import nn
import torch.nn.functional as F
from surface_patches import batchval,addr,reader,anchor,root,crop
from joint_surface_frame import JointRender
from read_visible_view import xy
from rgb_io import rows,key
def scene_head(tag='servoTime_1000'):
    st=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(st['keys'])==set(map(key,rows('fit')))
    assert not set(st['keys'])&set(map(key,rows('dev')+rows('test')))
    model=JointRender().cuda().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    return model
def logical_crop(center):
    a=xy(center[:,:3]).clamp(-2048.,2048.).round().long()-64
    return torch.stack([a[:,0].clamp(0,192),a[:,1].clamp(0,112)],1)
def seed_mask(ref,base):
    m0=torch.zeros((1,240,320,1),device=ref.device)
    m0[addr(base.long())]=ref[:,4:].permute(0,2,3,1)
    return m0.permute(0,3,1,2)
def byte(x):return (255*x.clamp(0.,1.)).round().byte().permute(0,2,3,1).contiguous()
@torch.inference_mode()
def observations(net,raw,im,cmd,prev,ref,top,meta):
    start=seed_mask(ref,top)
    out=[];package=[]
    coord=logical_crop(meta)
    for j in torch.arange(len(meta),device=meta.device).split(10):
        with torch.autocast('cuda',torch.bfloat16):
            y,s,_,_,_,_,_=net(raw[j],im.expand(len(j),-1,-1,-1),cmd[j],prev[j],start.expand(len(j),-1,-1,-1),meta[j])
        # RGB from frozen predictive decoder, visible and amodal probabilities, current and preceding predictions,
        # estimated command rendering, and first RGB at the current screen location.
        obs=torch.cat([y,s.sigmoid(),raw[j],prev[j],cmd[j],im.expand(len(j),-1,-1,-1)],1)
        package.append(byte(crop(obs,coord[j])))
        out.append(y)
    return torch.cat(out),torch.cat(package),coord

