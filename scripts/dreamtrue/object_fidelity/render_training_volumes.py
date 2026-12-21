"""Cache deterministic *predicted* pose and view fields for deferred rendering, fitted split only."""
from fit_pose_correspondences import observations,loadset,cache
from pose_correspondences import VisualPrior,center,apply,preview
from predict_render_pose import load
import sys,torch,time,numpy as np
def path(tag,probe,card):
    return cache/('observed_volumes_'+tag+('_probe'+str(card)if probe else '')+'.npz')
def pack(render):
    col=(render[:,:4].clamp(0,1)*255).round().byte()
    z=(render[:,4:]*32768).clamp_(0,65535).round_().int()
    return torch.cat([col,(z&255).byte(),(z>>8).byte()],1).permute(0,2,3,1)
def unpack(u):
    x=u.permute(0,3,1,2).float()
    return torch.cat([x[:,:4]/255.,(x[:,4:5]+x[:,5:]*256.)/32768.],1)
@torch.inference_mode()
def cache_volumes(tag,probe,card):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    model=load(tag)
    prior=VisualPrior('softPhotos')
    ds=loadset(probe)
    route,loc,basis,err,arm=observations(ds,'softPhotos')
    x,origin,_,_,poses,*_=ds
    n=ds[-2]if not probe else min(ds[-2],72)
    dv=torch.zeros(len(x),128,128,6,device='cuda',dtype=torch.uint8)
    pv=torch.zeros(n,17,device='cuda',dtype=torch.float)
    t=time.monotonic()
    for j,i in enumerate(torch.arange(n,device='cuda').split(24)):
        g=ds[-3][i]
        est=poses[i]
        fraction=((.53-err[g])/.23).clamp(0,1)[:,None]
        p=center(est,est[:,3:6]*(1.-fraction)+loc[g]*fraction)
        init=route[g],basis[g],err[g]
        patch=x[i].permute(0,3,1,2).float()/255.
        with torch.autocast("cuda",torch.bfloat16):
            final=apply(model,prior,patch,p,origin[i],init,arm[i])[-1]
        pv[i]=torch.cat([final[0],final[1]],1)
        dv[i]=pack(preview(prior,final[0],origin[i],init,128))
        if j in (0,2)or j%100==0:print(j,n,round(time.monotonic()-t,3),torch.cuda.max_memory_reserved()//1048576)
    assert pv.isfinite().all()
    with path(tag,probe,card).open('xb')as f:
        np.savez(f,pose=pv.cpu().numpy(),index=ds[-3][:n].cpu().numpy(),keys=ds[-1],volume=dv[:n].cpu().numpy())
    print('ready',tag,n,round(time.monotonic()-t,3))
if __name__=='__main__':cache_volumes(sys.argv[1],'--probe'in sys.argv,sys.argv[2])

