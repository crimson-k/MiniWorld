"""Offline supervision only for self-generated, pre-codec train-pair memory quality.
Deployment takes only emitted latents. Labels never set crop positions or weights at inference.
"""
import os,sys,json,time
import cv2,numpy as np
from pathlib import Path as P
from scipy.spatial.transform import Rotation
from rgb_io import D,rows,key,length
from fit_motion import native
from carry_surface import datasets,pathof
from measure_objects import region
root=P(os.environ['mc'])/'emitted_supervision'
gt=P(os.environ['scene'])/'gt'
cv2.setNumThreads(1)

def center(m):
    b=cv2.moments(m.astype('f'))
    if b['m00']<8:return None
    return np.array([b['m10'],b['m01']])/b['m00']

def judge(signal,label):
    raw=signal[:,:,:3].copy()
    m=label[:,:,7].copy()
    full=label[:,:,8].copy()
    valid=label[:,:,3].copy()
    fg=signal[:,:,3].astype('f')/255.
    support=np.maximum(signal[:,:,4].astype('f')/255.,fg)
    a=center(support)
    b=center(full>0)
    size=cv2.countNonZero(m)
    vis=size/max(cv2.countNonZero(full),1)
    pred=fg.sum()/max(1,support.sum())
    reject=[0.,0.,0.,0.,0.,vis,pred,size,0.,0.]
    if a is None or b is None or size<128:return reject
    # Compensate translation only. Do not punish a displaced but faithful surface as harshly.
    delta=np.rint(b-a).astype(np.int32)
    if max(np.abs(delta))>61:return reject
    h=np.c_[np.eye(2),delta].astype('f')
    pcam=cv2.warpAffine(raw,h,(128,128))
    pm=cv2.warpAffine(fg,h,(128,128))
    vismask=(m>0).astype('f')
    iou=np.minimum(pm,vismask).sum()/max(1.,np.maximum(pm,vismask).sum())
    src=label[:,:,:3].copy()
    psnr,edge,err,energy,contrast,occ=region(src,m,full,valid)(pcam)
    if np.isnan(edge):edge=0.
    texture=(np.exp(-err/(contrast+3.5)) if np.isfinite(err) else .4)
    blur=(min(1.,(energy+.35)/(contrast+.35)) if np.isfinite(energy) else .4)
    photo=np.exp(-cv2.absdiff(src,pcam)[m>0].mean()/38.)
    fidelity=.29*edge+.25*iou+.15*photo+.18*texture+.13*blur
    # Both blur and hallucinated shapes can fail. Reduce history reliability during strong occlusions.
    value=fidelity*np.clip((vis-.14)/.54,0.,1.)
    return value,edge,iou,texture,blur,vis,pred,size,photo,np.linalg.norm(delta)

def calc(args,metadata):
    part,s,a,r=args
    assert part in ('fit','dev') and r['split']=='train'
    case=key(r)
    dest=root/(part+'_'+s+'_'+case+'.npz')
    if dest.exists():return
    # Native stream and predicted boxes are locked before scoring against annotations.
    with np.load(a/(case+'.npz'))as f:latent=f['latent'][0].transpose(1,0,2,3).copy()
    with np.load(pathof(part,s,r))as f:signal=f['signal'][:,:5].transpose(0,2,3,1).copy();rect=f['rect']
    with np.load(gt/(case+'.npz'))as f:target=f['x'];pose=f['pose']
    with np.load(D/metadata[r['episode_index']])as f:e=f['E']
    assert len(latent)==len(signal)==len(pose)==len(target)
    tags=np.stack([judge(x,label[y:y+128,u:u+128])for (u,y),x,label in zip(rect,signal,target)]).astype('f')
    assert np.isfinite(tags).all()
    cam=-e[:,:3].T@e[:,3]
    rot=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    view=(rot.transpose(0,2,1)@(cam-pose[:,:3])[:,:,None]).squeeze(-1)
    view=(view/np.linalg.norm(view,axis=-1,keepdims=True).clip(1e-6)).astype('f')
    q=pose[:,3:7];rot=np.rad2deg(2*np.arccos(np.clip(np.abs(q@q[0]),0,1)))
    assert latent.shape[1:]==(48,15,20)
    with dest.with_suffix('.writing').open('wb')as f:
        np.savez(f,latent=latent.astype(np.float16),labels=tags,view=view,rotation=rot)
    dest.with_suffix('.writing').rename(dest)
    return tags
if __name__=='__main__':
    root.mkdir(exist_ok=True)
    metadata={r['episode_index']:r['reward']for r in map(json.loads,(D/'metadata_train.jsonl').read_text().splitlines())}
    work=datasets()
    if sys.argv[1]=='probe':work=work[:2]
    st=time.monotonic()
    for i,item in enumerate(work):
        out=calc(item,metadata)
        if out is not None and i%20==0:print(i+1,len(work),np.round(np.mean(out,0),3),round(time.monotonic()-st,1))
    if sys.argv[1]=='run':
        for series in ('fit_4000','dev_4000','dev_3000'):
            clips=list(root.glob(series+'_*.npz'))
            stats=np.vstack([np.load(f)['labels'][1:]for f in clips])
            print(series,len(clips),len(stats),np.percentile(stats,[5,25,50,70,95],axis=0).round(3))
    print('total',round(time.monotonic()-st,2))
