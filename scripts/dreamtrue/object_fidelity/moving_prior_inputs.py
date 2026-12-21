"""Build a causal moving prior from RGB registration, short motion and learned colour splats.
The RGB observation estimator runs at 1/4 rate. Extrapolation in between uses motion of
the most recent observed surfaces. A separate diagnostic can force an exact prefix check.
"""
import torch,numpy as np
from torch.nn import functional as F
from moving_radiance import project
from grip_observer import rotation
def update(photo,physical):
    h=torch.arange(len(physical),device=physical.device)//4
    assert len(photo)==int((len(physical)+3)//4)
    U=physical[:,6:15].reshape(-1,3,3)
    L=U@U[4*h].transpose(1,2)
    j=photo[h]
    p=physical[:,:3]+(L@(j[:,:3]-physical[4*h,:3]).unsqueeze(-1)).squeeze(-1)
    R=L@j[:,6:15].reshape(-1,3,3)
    a=j.clone()
    a[:,:3]=p;a[:,6:15]=R.flatten(1)
    return a
def fit_observations(ds):
    from prepare_surface_labels import root
    from render_training_volumes import path
    from motion_partitions import split
    from rgb_io import rows,key
    with np.load(path('followPhoto_2100',False,2))as d:
        ordinal=d['index'];motion=d['pose'];keys=list(d['keys'])
    assert set(ds[-1])<=set(keys)==set(map(key,rows('fit')))
    table={key(r):r for r in rows('fit')}
    x=ds[0];sizes=x[-1].tolist()
    combined=[];basis=[];code=[];err=[]
    for k,n in zip(ds[-1],sizes):
        with np.load(root/'grip_fit'/(k+'.npz'))as f:
            assert int(f['fold'])==split(table[k])
            phys=torch.from_numpy(f['pose'])
        predicted=torch.from_numpy(motion[ordinal==keys.index(k),:16])
        estimate=update(predicted,phys)
        assert len(estimate)==n
        combined.append(estimate)
        with np.load(root/'colour_orientation_softPhotos'/(k+'.npz'))as a:
            code.append(int(a['idx']));basis.append(a['base']);err.append(float(a['error']))
    info=torch.cat(combined).float().cuda(),torch.tensor(code,device='cuda'),torch.as_tensor(np.stack(basis),device='cuda').float(),torch.tensor(err,device='cuda')
    return info
def deployment(r):
    from surface_patches import root
    from rgb_io import key
    src=root/'followPhoto_2100_pose';fname=key(r)
    photo=torch.from_numpy(np.load(src/(fname+'.npy'))[::4]).cuda()
    physical=torch.from_numpy(np.load(root/'slipFitphysical_4300_contact'/(fname+'.npy'))).cuda()
    out=update(photo,physical)
    with np.load(src/(fname+'.npz'))as a:
        code=torch.tensor([int(a['estimate'])],device='cuda')
        basis=torch.from_numpy(a['view']).cuda().float().view(1,3,3)
        err=torch.tensor([float(a['error'])],device='cuda')
    return out,code,basis,err
def jitter(p):
    b=len(p)
    # Random in-plane and angular perturbations reduce dependence on the cleanest fits.
    strength=torch.rand((b,1),device=p.device).square()
    delta=torch.randn((b,6),device=p.device)*strength*p.new_tensor([.002,.002,.003,.04,.04,.043])
    r=rotation(delta[:,3:],torch.eye(3,device=p.device))
    x=p.clone()
    x[:,:3]+=delta[:,:3];x[:,6:15]=(r@x[:,6:15].reshape(b,3,3)).flatten(1)
    return x
def surface(splat,ctx,idx,group,origin,first,top,augment=False):
    p,which,basis,score=ctx
    with torch.autocast('cuda',enabled=False),torch.no_grad():
        t=p[idx]
        R=basis[group]
        if augment:t=jitter(t)
        v=t[:,6:15].reshape(-1,3,3)
        zmin=t[:,2,None,None,None]
        bed=splat(which[group],t[:,:3],v@R,origin)
        col,coverage,depth=bed
        d0=t[:,3:6]
        d0color,d0mask,d0depth=splat(which[group],d0,R,top)
        axis=torch.arange(128,device=p.device)
        grid=torch.stack(torch.broadcast_tensors(axis[None],axis[:,None]),-1)[None]
        cam=(origin[:,None,None]+grid-t.new_tensor([159.5,119.5]))/358.64218
        ray=torch.cat([cam,torch.ones_like(cam[...,:1])],3)
        xyz=ray*torch.where(coverage>.15,depth,zmin).permute(0,2,3,1)
        canonical=(xyz.flatten(1,2)-t[:,None,:3])@v+d0[:,None]
        xyz0=canonical.view_as(ray)
        coords=(project(xyz0)-top[:,None,None]-63.5)/64.
        source=F.grid_sample(torch.cat([first,d0color,d0mask,d0depth],1),coords,align_corners=False)
        observed=source[:,:5];rendered=source[:,5:8]
        weight=torch.exp(-(xyz0[...,2].unsqueeze(1)-source[:,9:]).abs()/.009)*source[:,8:9]
        valid=(coverage*observed[:,3:4]*weight).clamp(0.,1.)
        difference=(observed[:,:3]-rendered)*valid
        adjusted=(col+difference).clamp(0.,1.)
        energy=((depth-zmin)*8.).clamp(-1.,1.)
        trust=(1.-score[group].clamp(0.,1.))[:,None,None,None].expand_as(weight)
        # 3+1+1, 5,3,1,3,1
        out=torch.cat([col,coverage,energy,observed,rendered,valid,adjusted,trust],1)
    return out

