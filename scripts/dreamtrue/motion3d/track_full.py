import os,sys,json,time,torch,random
from pathlib import Path
import numpy as np
from models.SpaTrackV2.models.predictor import Predictor
from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
from safetensors.torch import load_model
root=Path(os.environ['dtroot'])
def load_tracker(front):
    name='SpatialTrackerV2_Front' if front else 'SpatialTrackerV2-Offline'
    config=json.loads((root/name/'config.json').read_text())
    model=(VGGT4Track if front else Predictor)(**config)
    absent,extra=load_model(model,str(root/name/'model.safetensors'),strict=False)
    print(name,'missing keys',absent,'unused dense keys',len(extra))
    assert not absent 
    assert all(k.startswith(tuple('spatrack.Track3D.'+s for s in ('dense_mlp','residual_embedding','scale_shift_tokens','upsample_transformer'))) for k in extra)
    model.eval().requires_grad_(False)
    model.to('cuda')
    return model if front else model.spatrack
def now():
    torch.cuda.synchronize();return time.monotonic()
def report(name,t):
    print(name,'seconds',round(now()-t,3),'alloc_MiB',round(torch.cuda.memory_allocated()/2**20),'peak_MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
def trans(x):
    return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def depth(front,x):
    if front is None: raise ValueError("VGGT4Track is required for depth")
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        z=front(x[None].contiguous())['points_map'][...,2].float()
        return (z/z[0].median()).clamp(.01,8.).contiguous()
def track(model, x, z, K,q, support=128,replace=0.6):
    T=len(x)
    pose=x.new_zeros(1,T,7);pose[:,:,3]=1.
    annots={'depth_gt':z[None],'intrs_gt':K[None,None].repeat(1,T,1,1),'use_extr':True,'poses_gt':pose}
    model.track_num=support
    with torch.random.fork_rng(devices=[x.get_device()]):
        torch.cuda.manual_seed(43)
        torch.random.default_generator.manual_seed(43)
        out=model((x[None]*255.).contiguous(),annots=annots,pts_q=q.clone(),full_point=True, fixed_cam=True,query_no_BA=True,stage=1,support_frame=0,iters_track=4,replace_ratio=replace)
    return [out[k][0,:,:len(q)].clone() for k in ['rgb_tracks','traj_est','vis_est','conf_pred']]
def unproject(uvz,K):
    return torch.cat([(uvz[...,:2]-K[:2,2])/K.diag()[:2]*uvz[...,2:],uvz[...,2:]],-1)
