"""One-time offline diagnosis of texture loss after the existing video export.
Only compares prior forecasts at two points. The evaluation suite is not changed.
No output video from this diagnostic can enter a ranking.
"""
from render_aligned_radiance import restore,canvas,pointModel,emit,read,deployment
from score_object_region import enc,metrics
from rgb_io import key,rows,length
from surface_patches import root
import torch,os,sys,numpy as np,json,time
from pathlib import Path
from torch.nn import functional as F
@torch.inference_mode()
def inspect_raw(model,raw,crops,valid):
    rgb=np.ascontiguousarray(raw[...,::-1])
    x=torch.from_numpy(rgb).cuda()
    out=torch.empty((len(x),3,210,280),device='cuda')
    # Batch equal-size rectangles for exactly the same antialiased bicubic resize as the global score.
    for width in np.unique(crops[valid,2]):
        rows=np.flatnonzero(valid&(crops[:,2]==width))
        height=int(width)*3//4
        ids,u,v=[torch.as_tensor(a,device='cuda',dtype=torch.long)for a in (rows,crops[rows,0],crops[rows,1])]
        a=v[:,None,None]+torch.arange(height,device='cuda')[None,:,None]
        b=u[:,None,None]+torch.arange(int(width),device='cuda')[None,None,:]
        patch=x[ids[:,None,None],a,b].permute(0,3,1,2).float()
        out[ids]=F.interpolate(patch,(210,280),mode='bicubic',antialias=True,align_corners=False)
    ids=torch.as_tensor(np.flatnonzero(valid),device='cuda')
    mean=out.new_tensor([.485,.456,.406])[None,:,None,None]
    std=out.new_tensor([.229,.224,.225])[None,:,None,None]
    f=torch.zeros(len(rgb),768)
    for j in ids.split(64):
        pp=(out[j].round().clamp_(0,255).div_(255.)-mean)/std
        f[j.cpu()]=model(pp).cpu()
    assert torch.isfinite(f).all()and ((f.norm(dim=1)>0).numpy()==valid).all()
    return f


def run(probe):
    torch.set_num_threads(1)
    area=Path(os.environ["localdir"])/'development48'
    tag='exposureLearndisturbed_2600'
    manifest=json.loads((root/(tag+'_tactile_dev48')/'summary.json').read_text())
    existing={(h['task'],h['episode']):h["scores"]for h in manifest};assert len(existing)==48
    scoring=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    mat=restore(tag);step='4000';splat=pointModel('pointFine_14600');arm=canvas('litArmatlas_4200')
    test=sorted(rows('dev'),key=length,reverse=True)
    start=time.monotonic();a=[]
    for i,r in enumerate(test[:1]if probe else test):
        torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
        frame=read(r,step)
        _,code,basis,error=deployment(r)
        motion=torch.from_numpy(np.load(root/'contactObserved_4400_touch'/(key(r)+'.npy'))).cuda()
        seq=emit(mat,frame,arm,(motion,code,basis,error),splat)
        # Critically, GT and the analysis model are only applied after pixels are produced.
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        with np.load(area/(key(r)+'.npz'))as d:crops,valid,dgt=d['crops'],d['valid'],d['gt']
        x=inspect_raw(scoring,seq,crops,valid)
        res=metrics(x,torch.from_numpy(dgt),valid)
        post=existing[r['task'],r['source_episode_index']]
        a.append([r['task'],key(r),*[p[k]for p in (res,post)for k in ('same_frame','adjacent')]])
        if i%8==0:print('records',i,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    for name in ['all']+sorted(set(m[0]for m in a)):
        print(name,len([m for m in a if name=='all'or m[0]==name]),np.mean([m[2:]for m in a if name=='all'or m[0]==name],axis=0))
    if not probe:
        with (root/'exposure_reproduction_audit.json').open('x') as stream:json.dump(a,stream)
if __name__=="__main__":run('--probe'in sys.argv)

