"""Fit differentiable appearance fields to supervised training photographs.
Their alpha, colour and depth later act as a prior inferred from a single RGB image.
"""
from photo_volume import *
from pathlib import Path
from prepare_surface_labels import root as data
from fit_causal_surface import root
from time import monotonic
from pack_volume_prior import pack
import sys,numpy as np
def reg(v):
    # Neighbouring samples on occupied cells should agree except at real colour edges.
    def L(e):return (e.square()+.02**2).sqrt().mean()
    return sum(L(torch.diff(v,d,dim=axis))for axis,d in [(1,1),(2,1),(3,1)])
def learn(tag,res,iters,n,probe,variant):
    torch.set_num_threads(1);torch.manual_seed(317)
    torch.backends.cuda.matmul.allow_tf32=False
    def x(a):return torch.as_tensor(a,device='cuda',dtype=torch.float)
    with np.load(data/('matter_grid_'+str(res)+('_trial'if probe else '')+'.npz')) as z:
        support=x(z['occupancy']);bounds=x(z['box']);tone=x(z['colour']);family=z['membership'];keys=z['keys']
    with np.load(data/'ray_labels.npz')as z:
        assert np.array_equal(z['keys'],keys)
        rays=torch.from_numpy(z['rays']).cuda()
        P,R=map(x,(z['P'],z['R']))
        ids=family[z['group']]
    count=len(tone)
    block=torch.empty((count,4,res,res,res),device='cuda')
    block[:,0]=(-1.1+support*2.6).clamp(-10.,.75)
    block[:,1:]=torch.logit(tone.clamp(.08,.94))[:,:,None,None,None]
    status=torch.zeros(count,device='cuda')
    t=monotonic()
    for group in range(count):
        if probe and not(bounds[group,1]>bounds[group,0]).all():continue
        eligible=torch.as_tensor(np.flatnonzero(ids==group),device='cuda')
        v=nn.Parameter(block[group])
        optimizer=torch.optim.Adam([v],lr=.17,fused=True)
        for j in range(1,iters+1):
            optimizer.param_groups[0]['lr']=.028+.135*(math.cos(j*math.pi/(iters+1))+1.)*.5
            which=eligible[torch.randint(len(eligible),(n,),device='cuda')]
            s=rays[which,torch.randint(rays.shape[1],(n,),device='cuda')].long()
            idx=s[:,0]+256*s[:,1]+65536*s[:,2]
            xy=torch.stack([idx%320,idx//320],1).float()
            rgb=s[:,3:6].float()/255.
            z=s[:,6];valid=z==3
            xy=xy+(torch.rand_like(xy)-.5)*.64
            pose=P[which];rot=R[which]
            e,r=camera(xy,pose,rot)
            a,b,depth,w,times,val=volume(v,bounds[group],e,r,res,True)
            mask=((z>1).float()-b).abs().mean()
            static=(w.detach()[...,None]*val[...,1:4].sigmoid()).sum(1)
            photo=(static-b.detach()[:,None]*rgb)
            free=a-b[:,None]*rgb
            amount=0. if variant=="shape"else .24
            residual=(1.-amount)*photo+amount*free
            loss_rgb=((residual.square()+.0004).sqrt().mean(1)*valid).sum()/valid.sum().clamp_min(1.)
            # Compact visible surfaces instead of foreground haze.
            cost=(w*(times*b[:,None]-depth[:,None]).abs()).sum(1).mean()
            entropy=(b*(1.-b)).mean()
            sparsity=(F.softplus(val[:,:,0])*.001).mean()
            tv=reg(v) if j%4==1 else 0.
            loss=1.8*mask+2.6*loss_rgb+.18*entropy+4.2*cost+sparsity+.018*tv
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([v],5.,error_if_nonfinite=True)
            optimizer.step()
            if j%4==0:
                with torch.no_grad():
                    blur=F.avg_pool3d(v[None],3,1,1,count_include_pad=False)[0]
                    v[0].lerp_(blur[0],.18)
                    v[1:].lerp_(blur[1:],.082)
            if j in [1,iters] or j%500==0:
                print('material',group,j,len(eligible),'losses',np.round([float(u.detach())for u in (loss,mask,loss_rgb,entropy,cost)],5).tolist(),'seconds',round(monotonic()-t,2),'peak',torch.cuda.max_memory_reserved()//1048576)
        status[group]=1.
        if probe:break
    if not probe:assert status.min()==1.
    with (root/(tag+'.pt')).open('xb')as f:
        torch.save(dict(volume=block.half().cpu(),bounds=bounds.cpu(),mapping=family.tolist(),keys=keys.flatten().tolist(),steps=iters),f)
    pack(tag,probe)
if __name__=='__main__':learn(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv,sys.argv[5])

