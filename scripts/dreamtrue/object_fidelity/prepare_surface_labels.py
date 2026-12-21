"""Offline fitting data. No identity, mesh, label or ground-truth input at test time."""
from common import *
from rgb_io import robot
from scipy.spatial.transform import Rotation
import time,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root=S.parent/'surface_train_20261216'
native=S.parent/'causal_memory_20261216'/'native_train_C4000'
def train_examples():
    train=read_rows('fit')
    pairs={r['pair']for r in train}
    assert len(train)==432 and len(pairs)==216
    for split in ('dev','test'):
        assert not pairs.intersection({r['pair'] for r in read_rows(split)})
    return train

def label_maps(pose,full,vis):
    # Fit an approximate visual hull using masks and poses of a single TRAIN trajectory.
    # A pixel in frame i is mapped to the same point in view 0. No asset shape or texture.
    # E transforms the world into the camera. Rotation maps local axes to world axes.
    R=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    T=pose[:,:3]@E[:,:3].T+E[:,3]
    # Visual rays sampled at 3.5 mm in the local frame around the origin of the tabletop object.
    ar=np.arange(-.156,.157,.0035,dtype='f')
    xyz=np.stack(np.meshgrid(ar,ar,ar,indexing='ij'),-1).reshape(-1,3)
    M=(K@np.concatenate((R,T[:,:,None]),2)).astype('f')
    def project(i,pts):
        p=pts@M[i,:,:3].T+M[i,:,3]
        uv=np.rint(p[:,:2]/np.maximum(p[:,2:],.01)).astype('i')
        return uv[:,0],uv[:,1],p[:,2]
    good=np.flatnonzero(np.sum(full>0,(1,2))>72)
    y=np.zeros((*full.shape,3),'i2')
    if not len(good) or not full[0].any():return y
    chosen=np.unique(np.r_[0,good[np.linspace(0,len(good)-1,min(len(good),14)).astype(int)]])
    for i in chosen:
        u,v,z=project(i,xyz)
        inview=(u>=0)&(u<320)&(v>=0)&(v<240)
        allowed=cv2.dilate(full[i],np.ones((3,3),'u1'))
        ok=(~inview)|(allowed[v.clip(0,239),u.clip(0,319)]>0)
        xyz=xyz[ok]
    if len(xyz)<60:return y
    def surface(i):
        u,v,z=project(i,xyz)
        inside=(u>=0)&(u<320)&(v>=0)&(v<240)&(z>0)
        depth=np.full(240*320,100.,'f')
        np.minimum.at(depth,(v[inside]*320+u[inside]),z[inside])
        return cv2.erode(depth.reshape(240,320),np.ones((3,3),'u1'))
    initial=surface(0)
    # Back-project a labelled visible pixel and reproject it into frame 0.
    invK=np.linalg.inv(K)
    for i in range(len(full)):
        v,u=np.nonzero(vis[i])
        if not len(u):continue
        z=surface(i)[v,u]
        a=np.stack((u,v,np.ones_like(u)),1)
        p=a@invK.T*z[:,None]
        reference=((p-T[i])@R[i]@R[0].T+T[0])@K.T
        xy=reference[:,:2]/np.maximum(reference[:,2:],.01)
        ui,vi=np.rint(xy).astype('i').T
        ok=(ui>=0)&(ui<320)&(vi>=0)&(vi<240)&(z<4)
        ui=ui.clip(0,319);vi=vi.clip(0,239)
        ok&=(vis[0,vi,ui]>0)&(np.abs(reference[:,2]-initial[vi,ui])<.014)
        # Store true visible and unoccluded correspondences as labels only.
        y[i,v,u,:2]=np.rint(xy.clip(-40,360)*32).astype('i2')
        y[i,v,u,2]=ok
    return y

def make(r,out):
    assert r['split']=='train'
    dest=out/(key(r)+'.npz')
    if dest.exists():return
    n=nframes(r);ii=np.arange(0,n,4)
    p=native/(key(r)+'.npz')
    if p.exists():
        with np.load(p)as f:
            assert f['episode']==r['source_episode_index'] and str(f['step'])==json.loads((O/'4000step/C/summary.json').read_text())['checkpoint']
            x=f['bgr']
    else:
        x=bgr(pred(X/'train_C4000',r),range(n))
    assert len(x)==n
    frames=np.concatenate((x[ii],x[(ii-1).clip(0)],robot(r,ii)),3)
    with np.load(S/'gt'/(key(r)+'.npz'))as f:gt=f['x'];pose=f['pose']
    assert len(gt)==len(ii)==len(pose)
    ref=bgr(D/r['video'],[0])[0]
    assert np.array_equal(ref,gt[0,:,:,:3])
    mask=gt[...,7:9].copy()
    uv=label_maps(pose,mask[...,1],mask[...,0])
    # The two input arrays are stored separately from all training targets.
    with dest.open('xb')as f:np.savez(f,images=frames,ref=ref,gt=gt[...,:3],masks=mask,uv=uv,native=p.exists())
    return key(r),len(gt),np.count_nonzero(uv[...,2])/(np.count_nonzero(mask[...,0])+1)
if __name__=='__main__':
    probe='--probe'in sys.argv
    d=root/('trial'if probe else 'fit')
    d.mkdir(exist_ok=True,parents=True)
    todo=train_examples()
    rows=sorted(todo,key=lambda r:(not (native/(key(r)+'.npz')).exists(),-nframes(r)))
    if probe:rows=rows[:5]+rows[96:101]
    t=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i,z in enumerate(pool.map(lambda r:make(r,d),rows)):
            if z and (probe or (i+1)%25==0):print(i+1,*z,round(time.monotonic()-t,3),flush=True)
    print('written',len(list(d.glob('*.npz'))),'elapsed',time.monotonic()-t)

