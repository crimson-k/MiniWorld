"""Train-only surface registration supervision. Multi-view masks are a prior, not a requirement.
Sweep depths on the ray in each target pixel, align to the first view, fit a robust match
and mark nonmatches as unavailable. All label generation data must precede held-out splits.
"""
import torch,sys,os,time
from torch.nn import functional as F
from prepare_surface_labels import E,K,root,key,S,nframes,train_examples,Rotation
import numpy as np
from collections import defaultdict
def avg(t,k):return F.avg_pool2d(t,k,1,k//2,count_include_pad=False)
def bgr(a):return torch.as_tensor(a,device='cuda').float()/255.
def sample(im,grid):
    n,s,h,w,_=grid.shape
    return F.grid_sample(im.expand(n,-1,-1,-1),grid.reshape(n,s*h,w,2),align_corners=False).view(n,im.size(1),s,h,w)
def index(v,ids):return v.gather(1,ids)
@torch.inference_mode()
def create(r):
    assert r['split']=='train'
    name=key(r)+'.npz'
    with np.load(root/'fit'/name)as f:
        old=torch.tensor(f['uv'],device='cuda').float()
        masks=bgr(f['masks'])
        x=bgr(f['gt'])
    with np.load(S/'gt'/name)as f:
        pose=f['pose']
    R=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    center=pose[:,:3]@E[:,:3].T+E[:,3]
    p=torch.tensor(center,device='cuda',dtype=torch.float32)
    rel=torch.tensor(R@R[0].T,device='cuda',dtype=torch.float32)
    n=len(x)
    assert n==len(rel)
    k=p.new_tensor([160.,120.]); focal=358.64218
    side=112
    a=torch.arange(side,device='cuda')
    vis=masks[:,:,:,0:1]
    ref=torch.cat([x[:1],vis[:1]],-1).permute(0,3,1,2).contiguous()
    # Select a compact training patch in the target frame. It is never an inference input.
    yy,xx=torch.meshgrid(torch.arange(240,device='cuda'),torch.arange(320,device='cuda'),indexing='ij')
    h=torch.stack([xx,yy],2)
    pos=(h[None]*vis).sum((1,2))/vis.sum((1,2)).clamp_min(1.)
    corner=torch.minimum((pos.round().long()-side//2).clamp_min(0),h.new_tensor([320-side,240-side]))
    stats=p.new_zeros(10)
    for i in torch.arange(n,device=p.device).split(12):
        coords=h[:side,:side]+corner[i,None,None]
        addr=(i[:,None,None],coords[:,:,:,1],coords[:,:,:,0])
        valid=vis[addr].permute(0,3,1,2); gt=x[addr].permute(0,3,1,2)
        ray=torch.cat([(coords-k)/focal,torch.ones_like(valid).permute(0,2,3,1)],3)
        # Epi-polar search around the known TRAINING object centre.
        d=torch.linspace(-.158,.158,83,device=p.device)[None,:,None,None]+p[i,2,None,None,None]
        ang=(ray.flatten(1,2)@rel[i]).reshape_as(ray)
        tr=p[0]-torch.bmm(p[i,None],rel[i]).squeeze(1)
        source=d[:,:,:,:,None]*ang[:,None]+tr[:,None,None,None]
        raster=focal*source[...,:2]/source[...,2:].clamp_min(.08)+k
        q=old[addr]
        old_uv=q[:,:, :,0:2]/32.
        old_conf=q[:,:,:,2][:,None]
        raster=torch.cat([raster,old_uv[:,None]],1)
        warped=sample(ref,(raster+.5)/k-1.)
        e=(warped[:,:3]-gt[:,:,None]).abs().mean(1)
        miss=(1.-warped[:,3]).abs()
        photo=e+.27*miss
        peer=(raster-old_uv[:,None]).square().sum(-1).sqrt().clamp_max(8.)*old_conf
        deviation=d-p[i,2,None,None,None]
        reg=torch.cat([(.20*deviation.abs()).expand(-1,-1,side,side),.47*(1.-old_conf)],1)
        def agg(v,s):
            return avg(v*valid,s)/avg(valid,s).clamp_min(.0001)
        a5=agg(photo,5)
        a9=agg(photo,9)
        cost=.16*photo+.40*a5+.44*a9+.003*peer+reg
        sel=cost.argmin(1,keepdim=True)
        selected=raster.gather(1,sel[:,:,:,:,None].expand(-1,-1,-1,-1,2))[:,0]
        # Reject new surfaces and shadows; never force a copy if there is no appearance match.
        good=(index(a5,sel)<.129)&(index(a9,sel)<.149)&(index(miss,sel)<.3)&(index(e,sel)<.215)
        ok=(good|(old_conf>.5))&(valid>.5)
        save=torch.cat((selected*32.,ok.permute(0,2,3,1).float()),-1)
        old[addr]=torch.where(ok.permute(0,2,3,1),save,torch.zeros_like(save))
        move=(p[i]-p[0]).norm(dim=1)>.015
        val=[valid,old_conf,ok.float(),e[:,-1:]*old_conf,index(e,sel)*ok]
        summary=torch.stack([v.flatten(1).sum(1) for v in val],1)
        stats+=torch.cat([summary[~move].sum(0),summary[move].sum(0)])
    return old.clamp(-32700,32700).round().short().cpu().numpy(),stats.cpu().numpy()
def run(probe):
    torch.set_num_threads(1)
    group=sorted(train_examples(),key=nframes,reverse=True)
    out=root/('stereo_trial' if probe else 'stereo_fit')
    out.mkdir(exist_ok=False)
    time0=time.monotonic();s=defaultdict(list)
    for i,r in enumerate(group[:3]if probe else group):
        y,q=create(r)
        assert np.isfinite(q).all()
        with (out/(key(r)+'.npz')).open('xb')as f:
            np.savez_compressed(f,uv=y,stats=q)
        s[r['task']].append(q)
        if i%72==0 or probe:print(i,'elapsed',round(time.monotonic()-time0,1),'memory MiB',torch.cuda.max_memory_reserved()//1048576)
    for task,items in s.items():
        t=np.stack(items).sum(0)
        n,o,z,a,b=t[5:]
        print(task,len(items),[round(x,4)for x in [o/max(n,1),z/max(n,1),a/max(o,1),b/max(z,1)]])
    print(len(list(out.glob('*.npz'))),'files',round(time.monotonic()-time0,2))
if __name__=='__main__':run('--probe'in sys.argv)
