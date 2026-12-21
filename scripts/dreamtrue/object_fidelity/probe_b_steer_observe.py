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
    raw=batchval(np.load(s))
    arm=batchval(robot(r,range(n)))
    f,top=anchor(loc,im,arm[:1])
    seq=[];pos=[];mask=[]
    for i in torch.arange(n,device='cuda').split(12):
        x,_,_,t=patches(loc,raw[i],raw[(i-1).clamp_min(0)],arm[i],im.expand(len(i),-1,-1,-1),top)
        seq.append(x);pos.append(t)
        with torch.autocast('cuda',torch.bfloat16):
            m=loc(raw[i],im.expand(len(i),-1,-1,-1),arm[i],raw[(i-1).clamp_min(0)])[1][2]
        mask.append((m[:,:2].sigmoid()*255).round().byte().cpu().numpy())
    y=estimate(model,(torch.cat(seq),f,torch.cat(pos).float(),top.float(),im.new_zeros(n,2,13)))
    return y[0].float().cpu().numpy(),np.concatenate(mask)

R=J/'steer16'/'matched'
def run(mode):
    torch.set_num_threads(1)
    loc=reader()
    w=torch.load(root/'visible_7200.pt',map_location='cpu',weights_only=False)
    assert not w['uses_arm'] and set(w['keys'])==set(map(key,rows('fit')))
    model=load_model('visible_7200')
    pool={r['episode_index']:r for r in rows('test')}
    t=time.monotonic()
    while True:
        for v in sorted(R.glob('*/*.npy')):
            if not v.stem.isdigit() or not v.with_suffix('.mp4').exists() or time.time()-v.stat().st_mtime<4:continue
            if mode=='pilot' and (v.stem!='920042' or v.parent.name!='zero'):continue
            dest=v.with_suffix('.view.npz')
            if dest.exists():continue
            r=pool[int(v.stem)]
            p,m=observe(r,loc,model,v)
            tmp=dest.with_suffix('.part')
            with tmp.open('wb') as fp:np.savez_compressed(fp,p=p,m=m)
            tmp.replace(dest)
            print('READ',v.parent.name,v.stem,p[-1],round(time.monotonic()-t,1),torch.cuda.max_memory_reserved()//1048576,flush=True)
        if mode!='watch' or len(list(R.glob('*/*.view.npz')))>=54 or time.monotonic()-t>1550:break
        time.sleep(8)
if __name__=='__main__':run(sys.argv[1])

