"""Prepare colour and geometry observations from a fixed, causal scene decoder."""
import torch,numpy as np
from emit_actor_layers import load_actor,inputs_for
from particle_observations import logical_crop,addr,crop,batchval,byte
from surface_patches import anchor
from frame_memory_inputs import reader,load_cmd,read_response,ArmRenderer,Fields
from rgb_io import robot,read_video,D,rows,key,length
from common import S
def base_model():
    return load_actor('actorVideo_2500',False)
def suite():
    return (reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
@torch.inference_mode()
def observe(net,raw,prev,info,ref_corner):
    im,m0,pose,tf,cmd,field=info
    y=[];patch=[];coords=[]
    center=logical_crop(pose)
    for t in torch.arange(len(cmd),device=im.device).split(8):
        img=im.expand(len(t),-1,-1,-1)
        with torch.autocast('cuda',torch.bfloat16):
            rgb,logits,grid,_,ok,initial,gate,arm=net(raw[t],img,cmd[t],prev[t],m0.expand(len(t),-1,-1,-1),pose[t],field[t],tf[t])
        # Current decoded output (3), predicted visible/full mask (2), RGB C (3),
        # raw robot fields (8), reference match (3), availability, gate (2),
        # the same location in the first observation (3), lighting on arm (3).
        obs=torch.cat([rgb,logits.sigmoid(),raw[t],field[t],initial,ok.sigmoid(),gate,img,arm],1)
        assert obs.shape[1]==27
        uv=(grid+1.)*net.centre-.5-ref_corner[:,None,None].float()
        patch.append(byte(crop(obs,center[t])))
        coords.append((uv[addr(center[t])]*32).clamp(-30000,30000).round().short())
        y.append(rgb)
    return torch.cat(y),torch.cat(patch),torch.cat(coords),center
@torch.inference_mode()
def deploy(net,all_render,r,C):
    info=inputs_for(r,all_render)
    im,_,pose,*_=info
    first,top=anchor(all_render[0],im,batchval(robot(r,[0])))
    prior=batchval(C)
    prev=torch.cat([prior[:1],prior[:-1]])
    y,patch,uv,center=observe(net,prior,prev,info,top)
    return y,patch,uv,center,pose,first,top

