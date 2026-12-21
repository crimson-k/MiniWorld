"""Deployment. Independent visual state and command state, updated causally."""
from causal_view_infer import packet,load_model,estimate
from infer_command_motion import load_cmd,command_infer
from rgb_io import rows,key
from surface_patches import root
from observe_command import ObjectObserver
from torch.nn import functional as F
import torch

def load_filter(tag,probe=False):
    st=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    if not probe:assert set(st['keys'])==set(map(key,rows('fit')))
    assert not set(st['keys'])&set(map(key,rows('dev')+rows('test')))
    model=ObjectObserver(st['align']).cuda().eval()
    model.load_state_dict(st['weights'])
    return model

def flatten(out):
    p,R,q,logit=out
    return torch.cat([p,q.expand(len(p),-1),R.flatten(1),logit[:,None]],1)
@torch.inference_mode()
def sources(obs,forecaster,visual):
    x,first,top,base,arm=obs
    packet0=(F.avg_pool2d(first,2),base,arm[None])
    return F.avg_pool2d(x,2),top,arm,flatten(command_infer(forecaster,packet0)),flatten(estimate(visual,obs))
@torch.inference_mode()
def correct(net,packet):
    n=len(packet[0]);idx=torch.arange(n,device='cuda')
    views=[]
    for k in range(4):
        with torch.autocast('cuda',torch.bfloat16):views.append(net(*(a[k::4][None]for a in packet)))
    order=torch.cat([idx[k::4]for k in range(4)]).argsort()
    def merge(i):return torch.cat([v[i][0]for v in views],0)[order]
    return merge(0),merge(1),views[0][2][0],merge(3)

