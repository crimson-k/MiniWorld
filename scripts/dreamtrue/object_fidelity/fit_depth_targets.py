"""Training-only visual hull labels: front and back depth relative to the object origin.
No CAD geometry or identity labels. Generated from silhouettes and measured training poses.
"""
from prepare_surface_labels import train_examples,root,key,nframes,K,E,S,Rotation
import numpy as np,torch,sys,time
from torch.nn import functional as F
@torch.no_grad()
def targets(row):
    assert row['split']=='train'
    name=key(row)+'.npz'
    with np.load(root/'observation_fit'/name)as f:left,top=f['first'].astype(int)
    with np.load(S/'gt'/name)as f:
        mask=f['x'][...,8]
        pose=f['pose']
    R=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    center=pose[:,:3]@E[:,:3].T+E[:,3]
    valid=np.flatnonzero((mask>0).sum((1,2))>80)
    ar=R@R[0].T
    shift=center-(ar@center[0])
    out=np.zeros((128,128,3),'f')
    if len(valid)<2:return out
    angle=np.linalg.norm(ar-np.eye(3),axis=(1,2))
    disp=np.linalg.norm(center-center[:1],axis=1)
    activity=valid[(angle[valid]>.07)|(disp[valid]>.015)]
    if len(activity)<2:return out
    chosen=np.unique(np.r_[valid[0],activity[np.linspace(0,len(activity)-1,min(len(activity),22)).round().astype(int)]])
    v,u=np.nonzero(mask[0,top:top+128,left:left+128])
    if not len(u):return out
    proj=torch.tensor((K@np.concatenate([ar,shift[...,None]],2))[chosen],dtype=torch.float,device='cuda')
    mat=torch.tensor(mask[chosen],device='cuda',dtype=torch.float)
    mat=F.max_pool2d(mat[:,None],3,1,1)[:,0]>0.
    samples=np.stack((u+left,v+top,np.ones_like(v)),axis=1)
    rays=torch.tensor(samples@np.linalg.inv(K).T,dtype=torch.float,device='cuda')
    levels=torch.linspace(-.18,.18,101,device='cuda')
    near,far,weight=[],[],[]
    quality=min(1.,float(np.max(angle[chosen]))/.55+float(np.max(disp[chosen]))/.45)
    for patch in rays.split(512):
        # Unproject into the first camera and project through every available training silhouette.
        a=proj[:,:,:3]@patch.T
        y=a[:,:,:,None]*(levels+float(center[0,2]))+proj[:,:,3,None,None]
        u0,v0=(y[:,:2]/y[:,2:3].clamp_min(.04)).round().long().unbind(1)
        outside=(u0<0)|(u0>=320)|(v0<0)|(v0>=240)
        hit=mat[torch.arange(len(proj),device='cuda')[:,None,None],v0.clamp(0,239),u0.clamp(0,319)]
        alive=((~outside)&(~hit)).sum(0)<=int(len(proj)>=15)
        first=levels[alive.float().argmax(1)]
        last=levels[100-alive.flip(1).float().argmax(1)]
        cert=(last>=first)&(first>-.18)&(last<.18)
        near.append(first);far.append(last);weight.append(quality*cert)
    out[v,u]=torch.stack([torch.cat(k)for k in (near,far,weight)],1).cpu().numpy()
    return out
def run(probe):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    group=sorted(train_examples(),key=nframes,reverse=True)
    store=root/('rayfit_trial'if probe else 'rayfit')
    store.mkdir(exist_ok=True)
    t=time.monotonic();count=0
    for j,r in enumerate(group[:6] if probe else group):
        dst=store/(key(r)+'.npy')
        if dst.exists():continue
        y=targets(r)
        assert np.isfinite(y).all()
        count+=np.count_nonzero(y[:,:,2])
        with dst.open('xb')as f:np.save(f,y)
        if j%75==0 or probe:print(j,count,round(time.monotonic()-t,2))
    print('completed',len(list(store.glob('*.npy'))),count,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run('--probe'in sys.argv)

