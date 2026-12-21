"""Causal command-only path. Inputs are strictly first image and commanded joints rendered with calibrated FK."""
from command_motion import CommandMotion,rigid_library
from appearance_fk import arm_frames
from surface_patches import batchval,anchor,reader,root
from rgb_io import rows,key,D,length,robot,read_video
import torch,numpy as np
import torch.nn.functional as F

def load_cmd(tag,probe=False):
    state=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    if not probe:assert set(state['keys'])==set(map(key,rows('fit')))
    assert not set(state['keys']) & set(map(key,rows('dev')+rows('test')))
    model=CommandMotion(state['rigid']).eval().cuda()
    model.load_state_dict(state['weights'])
    return model
@torch.inference_mode()
def cmd_packet(r,locator):
    im=batchval(read_video(D/r['video'],[0]))
    arm=batchval(robot(r,[0]))
    first,base=anchor(locator,im,arm)
    a=torch.from_numpy(arm_frames(r,range(length(r)))).cuda()
    return F.avg_pool2d(first,2),base.float(),a[None]
@torch.inference_mode()
def command_infer(net,pack):
    with torch.autocast('cuda',torch.bfloat16):
        out=net(*pack)
    return tuple(v[0] for v in out)

