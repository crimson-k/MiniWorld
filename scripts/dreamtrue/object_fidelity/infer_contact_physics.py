"""Causal command-only path. Inputs are strictly first image and commanded joints rendered with calibrated FK."""
from contact_physics import ContactMotion,commands,response_motion
from infer_hand_response import read_response,predict
from functools import lru_cache
@lru_cache(1)
def servo():
    net,keys=read_response('motorFull_3200')
    assert keys==set(map(key,rows('fit')))
    return net
from surface_patches import batchval,anchor,reader,root
from rgb_io import rows,key,D,length,robot,read_video
import torch,numpy as np
import torch.nn.functional as F

def load_cmd(tag,probe=False):
    state=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    if not probe:assert set(state['keys'])==set(map(key,rows('fit')))
    assert not set(state['keys']) & set(map(key,rows('dev')+rows('test')))
    model=ContactMotion().eval().cuda()
    model.load_state_dict(state['weights'])
    return model
@torch.inference_mode()
def cmd_packet(r,locator):
    im=batchval(read_video(D/r['video'],[0]))
    arm=batchval(robot(r,[0]))
    first,base=anchor(locator,im,arm)
    delta,_=predict(servo(),r,first,base)
    q,tr=commands(r)
    a=torch.from_numpy(response_motion(q,tr,delta)).cuda()
    return F.avg_pool2d(first,2),base.float(),a[None]
@torch.inference_mode()
def command_infer(net,pack):
    with torch.autocast('cuda',torch.bfloat16):
        out=net(*pack)
    return tuple(v[0] for v in out)


