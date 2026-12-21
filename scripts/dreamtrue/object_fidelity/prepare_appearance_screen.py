"""Prepare dev-only independent crops of the C distribution and optional synthetic stress controls.
Only the training subset of these clips is used by the second-stage filter.
"""
import os,json,time,sys
import numpy as np,cv2
from pathlib import Path as P
from appearance_screen import vec,causal,damage
from rgb_io import rows,key
from carry_surface import datasets,pathof
source=P(os.environ['mc'])/'emitted_supervision'
target=P(os.environ['mc'])/'gate_descriptors'
def one(part,s,a,r):
    name=part+'_'+s+'_'+key(r)+'.npz'
    dst=target/name
    if dst.exists():return
    assert r['split']=='train'
    with np.load(pathof(part,s,r))as f:img=f['signal'][:,:6].transpose(0,2,3,1).copy()
    feat=np.stack([vec(x)for x in img])
    assert np.isfinite(feat).all()
    # Image quality annotation is only read after all genuine features are computed.
    with np.load(source/name)as f:y=f['labels'];v=f['view']
    turn=(v*v[0]).sum(-1)<np.cos(np.deg2rad(20))
    ix=np.nonzero((y[:,0]>.82)&(np.arange(len(y))>0))[0][::4]
    negative=[]
    if len(ix):
        for m in range(3):
            bad=np.stack([vec(damage(img[j],m,(-1.)**j))for j in ix])
            negative.append(causal(bad,feat[:1],feat[ix-1]))
    x=causal(feat)
    controls=np.stack(negative)if len(negative)else np.empty((3,0,x.shape[1]),dtype='f')
    with dst.with_suffix('.writing').open('wb')as f:np.savez(f,x=x,y=y,turn=turn,idx=ix,controls=controls)
    dst.with_suffix('.writing').rename(dst)
if __name__=='__main__':
    target.mkdir(exist_ok=True)
    st=time.monotonic()
    jobs=datasets()
    if sys.argv[1]=='probe':jobs=jobs[:2]
    for j,d in enumerate(jobs):
        one(*d)
        if j%30==0:print('record',j+1,len(jobs),round(time.monotonic()-st,2))
    print('ready',len(jobs),round(time.monotonic()-st,2))
