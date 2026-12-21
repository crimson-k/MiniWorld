"""Deployment path. No annotation, trajectory ID features, simulation state, or texture assets.
Inputs are the first image, the command sequence and the raw MiniWorld forecast.
"""
from particle_observations import *
from infer_command_motion import load_cmd,command_infer
from infer_hand_response import predict,read_response,ArmRenderer
from appearance_fk import arm_frames
from rgb_io import robot,read_video,D,length
from depth_object import MaterialPoints
import numpy as np
def load_stack(trial=False):
    return reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),scene_head()
def load_object(kind,probe):
    state=torch.load(root/(kind+'.pt'),weights_only=False,map_location='cpu')
    if not probe:assert set(state['keys'])==set(map(key,rows('fit')))
    assert not set(state['keys'])&set(map(key,rows('dev')+rows('test')))
    m=MaterialPoints(state['volume']).cuda().eval().to(memory_format=torch.channels_last)
    m.load_state_dict(state['weights'])
    return m
@torch.inference_mode()
def signal(models,r):
    eye,pose_model,motor,render,scene=models
    n=length(r)
    image=batchval(read_video(D/r['video'],[0]))
    ref,base=anchor(eye,image,batchval(robot(r,[0])))
    cmd=torch.from_numpy(arm_frames(r,range(n))).cuda().unsqueeze(0)
    pos,rot,source,ok=command_infer(pose_model,(F.avg_pool2d(ref,2),base.float(),cmd))
    meta=torch.cat([pos,source.expand(n,-1),rot.flatten(1),ok[:,None]],1)
    _,arm_map=predict(motor,r,ref,base)
    commands=batchval(render(arm_map,slice(None)))
    return image,commands,ref,base,meta
@torch.inference_mode()
def infer_frame(net,context,origin,ref,base,meta):
    frames=[]
    unit=torch.arange(128,device=meta.device)
    edge=(torch.minimum(unit,127-unit).float()/9.).clamp(0.,1.)
    border=edge[:,None]*edge[None,:]
    for i in torch.arange(len(context),device=meta.device).split(10):
        x=context[i].permute(0,3,1,2).float()/255.
        with torch.autocast('cuda',torch.bfloat16):
            pic=net(x,ref.expand(len(i),-1,-1,-1),base.expand(len(i),-1).float(),meta[i],origin[i].float())[0]
        frames.append((pic-x[:,:3]).permute(0,2,3,1)*border[None,:,:,None])
    return torch.cat(frames)
@torch.inference_mode()
def render_outputs(models,nets,r,forecast):
    image,commands,ref,base,meta=signal(models,r)
    x=batchval(forecast)
    prev=torch.cat([x[:1],x[:-1]])
    bg,context,origin=observations(models[-1],x,image,commands,prev,ref,base,meta)
    crops=addr(origin.long())
    for tag,net in nets.items():
        final=bg.permute(0,2,3,1).clone()
        final[crops]+=infer_frame(net,context,origin,ref,base,meta)
        assert torch.isfinite(final).all()
        yield tag,final.clamp(0,1).mul(255).round().byte().cpu().numpy()

