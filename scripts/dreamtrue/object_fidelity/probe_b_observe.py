"""Offline readout of the archived B videos. Never consumed by generator or probes."""
import os,sys,time,json
from pathlib import Path
import numpy as np,torch
from rgb_io import D,O,read_video,robot,pred,key,length,sha,rows
from causal_view_infer import load_model,estimate
from surface_patches import batchval,reader,anchor,patches,root
from common import E
J=Path(os.environ['job']); dest=J/'observed';dest.mkdir(exist_ok=True)
@torch.inference_mode()
def observe(r,loc,model,s):
    n=length(r)
    im=batchval(read_video(D/r['video'],[0]))
    raw=batchval(read_video(s,range(n)))
    arm=batchval(robot(r,range(n)))
    f,top=anchor(loc,im,arm[:1])
    seq=[];pos=[]
    for i in torch.arange(n,device='cuda').split(12):
        x,_,_,t=patches(loc,raw[i],raw[(i-1).clamp_min(0)],arm[i],im.expand(len(i),-1,-1,-1),top)
        seq.append(x);pos.append(t)
    y=estimate(model,(torch.cat(seq),f,torch.cat(pos).float(),top.float(),im.new_zeros(n,2,13)))
    return tuple(v.float().cpu().numpy() for v in y)
def run(pilot):
    torch.set_num_threads(1)
    loc=reader()
    w=torch.load(root/'visible_7200.pt',map_location='cpu',weights_only=False)
    assert not w['uses_arm'] and set(w['keys'])==set(map(key,rows('fit')))
    model=load_model('visible_7200')
    pool=sorted(rows('test'),key=length,reverse=True)
    if pilot:pool=pool[:1]
    t=time.monotonic()
    for i,r in enumerate(pool):
        path=dest/(key(r)+'.npz')
        if path.exists():continue
        b=pred(O/'4000step/B/inference',r)
        p,z,_,_=observe(r,loc,model,b)
        # Matched GT image calibration is kept separate and used for scoring only.
        g,q,_,_=observe(r,loc,model,D/r['video'])
        np.savez(path,video=p,rot=z,reference=g,refrot=q,source_sha=sha(b))
        if i%10==0:print(i,key(r),p.shape,round(time.monotonic()-t,1),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run('pilot' in sys.argv)

