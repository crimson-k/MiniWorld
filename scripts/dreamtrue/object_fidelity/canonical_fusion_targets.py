"""Infer a common appearance vocabulary from the 216 FITTING scenes only.
Targets of canonical shape and colour supervision are constructed from segmented
training photographs. No object catalogue or model IDs enter the process.
"""
import os,torch,time,cv2,sys,json
import numpy as np
import torch.nn.functional as F
from common import S,key,K,E
from prepare_surface_labels import train_examples,root
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def fit_pairs():
    g={}
    for r in train_examples():g.setdefault(r['pair'],[]).append(key(r))
    assert len(g)==216 and all(len(v)==2 for v in g.values())
    return sorted([sorted(v)for v in g.values()])
def observe(names):
    xy=[];rgb=[]
    for k in names:
        with np.load(S/'gt'/(k+'.npz'))as f:
            xy.append(f['pose'])
            a=f['x'];rgb.append(np.concatenate([a[...,:3],a[...,7:9]],-1))
    pg=np.concatenate(xy);rgb=np.concatenate(rgb)
    P=pg[:,:3]@E[:,:3].T+E[:,3];R=E[:,:3]@Rotation.from_quat(pg[:,[4,5,6,3]]).as_matrix()
    center=(-P[:,None,:]@R)[:,0]
    return rgb,P.astype('f'),R.astype('f'),center.astype('f')
def farthest(views,rgb,limit):
    usable=(rgb[...,4]>0).sum((1,2))>85
    pos=views/np.linalg.norm(views,axis=1,keepdims=True)
    keep=[0];err=np.full(len(pos),np.inf)
    while len(keep)<limit:
        delta=np.square(pos-pos[keep[-1]]).sum(1)
        err=np.minimum(err,delta)
        err[~usable]=0.
        if err.max()<.000004:break
        keep.append(err.argmax())
    return np.asarray(keep)
def project(pts,R,P):
    v=pts[None]@R.transpose(-1,-2)+P[:,None,:]
    uv=v[...,:2]*(358.64218/v[...,2:].clamp_min(.07))
    uv=uv+uv.new_tensor([159.5,119.5])
    return uv,v[...,2]
def sample(field,uv):
    return F.grid_sample(field,((uv+.5)/uv.new_tensor([160.,120.])-1.)[:,None],align_corners=False,padding_mode='border')[:,:,0]
def convert(x):return torch.as_tensor(x,device='cuda',dtype=torch.float)
def smooth_hull(xyz,m,R,P):
    field=[]
    for pic in m:
        a=(pic>0).astype(np.uint8)
        field.append(cv2.distanceTransform(a,2,3)-cv2.distanceTransform(1-a,2,3))
    field=convert(np.stack(field))[:,None]
    acc=[]
    for chunk in xyz.split(70000):
        uv,d=project(chunk,R,P)
        on=(uv>=0).all(2)&(uv<uv.new_tensor([319.,239.])).all(2)
        signed=sample(field,uv)[:,0]
        signed=torch.where(on,signed,100.)
        m=signed.amin(0)
        acc.append(torch.where(on[0],m,-60.))
    return torch.cat(acc)
def dimensions():
    axis=torch.arange(-44,45,device='cuda')*.004
    xyz=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),3)
    return xyz
def colour_features(rgb):
    color=rgb[...,:3][rgb[...,3]>0].astype(np.int64)
    hist=np.bincount((color//32)@np.array([64,8,1]),minlength=512).astype('f')
    return np.sqrt(hist/max(1,hist.sum()))
def extract(data,xyz):
    rgb,pos,rmat,eye=data
    ids=farthest(eye,rgb,24)
    labels=rgb[ids]
    R,P=convert(rmat[ids]),convert(pos[ids])
    dist=smooth_hull(xyz.flatten(0,2),labels[...,4],R,P).reshape(xyz.shape[:3])
    # Pool full shapes using a soft silhouette tolerance.
    cube=(dist+1.4).clamp(0.,1.)
    dots=F.avg_pool3d(cube[None,None],4,4)[0,0]
    dims=xyz[cube>.5]
    box=torch.stack([dims.amin(0),dims.amax(0)]) if len(dims)else torch.zeros(2,3,device='cuda')
    panel=labels[0]
    y,x=np.nonzero(panel[...,4]);center=np.array([x.mean(),y.mean()]).round().astype('i') if len(y)else [160,120]
    target=np.clip(center-np.array([55,50]),[0,0],[210,140])
    u,v=target
    return dots.cpu().numpy().astype('f2'),box.cpu().numpy(),colour_features(rgb),panel[v:v+100,u:u+110,:3].copy(),len(ids)
def run(probe):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    pairs=fit_pairs()
    if probe:
        pairs=sorted(pairs,key=lambda kv:-sum((S/'gt'/(k+'.npz')).stat().st_size for k in kv))[:4]
    xyz=dimensions(); out=[];t=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        todo=[pool.submit(observe,k)for k in pairs[:3]]
        for i,names in enumerate(pairs):
            data=todo.pop(0).result()
            if i+3<len(pairs):todo.append(pool.submit(observe,pairs[i+3]))
            out.append(extract(data,xyz))
            if probe or i%25==0:print('hull',i,out[-1][1].round(3).tolist(),'views',out[-1][4],round(time.monotonic()-t,2))
    print('CPU target generation complete',len(pairs),'peak VRAM',torch.cuda.max_memory_reserved()//1048576)
    path=root/('shape_signature_pilot.npz'if probe else 'shape_signature.npz')
    with path.open('xb')as f:np.savez(f,keys=np.asarray(pairs),**{k:np.stack(v)for k,v in zip(['shape','box','tone','tile','count'],zip(*out))})
if __name__=='__main__':run('--probe'in sys.argv)

