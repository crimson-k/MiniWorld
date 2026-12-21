"""Build strictly causal per-frame scene evidence. No target fields or asset identifiers."""
from rgb_io import rows,key,read_video,D,robot,length
from surface_patches import root,batchval,reader,anchor
from particle_observations import seed_mask
from temporal_material import relative,RegisteredViews
from fine_arm import FineArm
from infer_command_motion import command_infer,load_cmd,arm_frames
from infer_hand_response import read_response,predict,ArmRenderer
from servo_fields import Fields
from read_visible_view import xy
from common import E
import torch, numpy as np
from torch.nn import functional as F
SIDE=96
def material(tag='shadeSemantic_2600'):
    state=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(state['keys'])==set(map(key,rows('fit')))
    net=FineArm().cuda().to(memory_format=torch.channels_last).eval()
    net.load_state_dict(state['model'])
    return net
def cell(coords):
    a=torch.arange(SIDE,device=coords.device)
    return torch.arange(len(coords),device=coords.device)[:,None,None],coords[:,1,None,None]+a[None,:,None],coords[:,0,None,None]+a[None,None,:]
def patch(x,p):return x.permute(0,2,3,1)[cell(p)]
def move_to(p):
    xy0=xy(p[:,:3]).clamp(-600.,900.).round().long()-SIDE//2
    return torch.stack([xy0[:,0].clamp(0,320-SIDE),xy0[:,1].clamp(0,240-SIDE)],1)
def byte(x):
    return x.clamp(0,1).mul_(255).round_().byte()
@torch.no_grad()
def optical_link(field,pose,grid,idx,tensor,frames):
    # Three candidate coordinate changes: robot links, target, static camera background.
    # Natural motions are kept, with only implausibly large jumps clipped outside the crop.
    dest=move_to(pose[idx]);prev=(idx-1).clamp_min(0)
    T,objectT=relative(tensor[idx],tensor[prev],pose[idx],pose[prev])
    d=(field[:,:,:,4]+256.*field[:,:,:,5])*(255./32768.)
    links=(field[:,:,:,6]*255./12.).round().long().clamp(0,19)
    i=torch.arange(len(idx),device=idx.device)[:,None,None]
    k=pose.new_tensor([160.,120.])
    uv=grid+dest[:,None,None]-k
    direction=torch.cat([uv/358.64218,torch.ones_like(uv[...,:1])],-1)
    def warp(z,A):
        p=z[...,None]*direction
        v=(A[...,:3]@p[...,None])[...,0]+A[...,3]
        return v[...,:2]/v[...,2:].clamp_min(.1)*358.64218-uv
    gripper=warp(d,T[i,links])*field[:,:,:,3:4]
    target=warp(pose[idx,2,None,None],objectT[:,None,None])
    return torch.cat([gripper,target],-1).clamp(-96,96)
@torch.inference_mode()
def sequence(net,render,raw,im,ref,top,pose,motors):
    cmd_r,field_r=render
    # Keep the renderer independent from object appearance. Its meshes are for the two arms only.
    cmd=batchval(cmd_r(motors,slice(None)))
    fields=batchval(field_r(motors,slice(None)))
    m0=seed_mask(ref,top)
    x=batchval(raw)
    origin=move_to(pose)
    tf=torch.from_numpy(motors[0].reshape(-1,20,3,4)).cuda()
    u=torch.arange(SIDE,device=x.device,dtype=torch.float)
    grid=torch.stack(torch.broadcast_tensors(u[None,:],u[:,None]),2).unsqueeze(0)
    observations=[];motion=[];outputs=[]
    for ix in torch.arange(len(x),device=x.device).split(10):
        with torch.autocast('cuda',torch.bfloat16):
            image,mask,_,_,occ,warp,gate=net(x[ix],im.expand(len(ix),-1,-1,-1),cmd[ix],x[(ix-1).clamp_min(0)],m0.expand(len(ix),-1,-1,-1),pose[ix],fields[ix])
        l=origin[ix];rawfields=patch(fields[ix],l)
        # RGB before/after, foreground/whole object, warped first appearance and its match confidence,
        # local surface normals, robot coverage and fingertip support. All signals are generated.
        data=patch(torch.cat([image,x[ix],mask.sigmoid(),warp,occ.sigmoid(),gate],1),l)
        observations.append(byte(torch.cat([data,rawfields[:,:,:,:4],rawfields[:,:,:,7:]],-1)))
        motion.append((optical_link(rawfields,pose,grid,ix,tf,len(x))*64).round().short())
        outputs.append(image.permute(0,2,3,1))
    return torch.cat(observations),torch.cat(motion),origin,torch.cat(outputs)
@torch.inference_mode()
def infer_system():
    return (reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],material(),(ArmRenderer(),Fields()))
@torch.inference_mode()
def infer_context(r,system,forecast):
    sort,angles,motor,net,rd=system
    im=batchval(read_video(D/r['video'],[0]))
    first,base=anchor(sort,im,batchval(robot(r,[0])))
    n=length(r)
    a=torch.from_numpy(arm_frames(r,range(n))).cuda()
    P,R,Q,U=command_infer(angles,(F.avg_pool2d(first,2),base.float(),a[None]))
    motion=torch.cat([P,Q.expand(n,-1),R.flatten(1),U[:,None]],1)
    commanded=predict(motor,r,first,base)[1]
    assert len(forecast)==n and len(motion)==n
    return sequence(net,rd,forecast,im,first,base,motion,commanded)

