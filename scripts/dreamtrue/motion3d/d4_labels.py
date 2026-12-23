"""Training only: reproject the same compound collision hulls as D2 at the measured pose."""
import json, os, resource, sys
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

base=Path(os.environ['rid'])
data=Path(os.environ['D15_GT'])
forecast=Path(os.environ['PHYSX_FORECAST'])
dest=Path(os.environ['D4_LABELS'])
names=json.loads((base/'ids.json').read_text())['names']
index=json.loads((forecast/'index.json').read_text())['all']
cv2.setNumThreads(1)

@lru_cache(None)
def mesh(asset):
    with np.load(base/f'mesh{names.index(asset)}.npz') as z:
        parts=[z[k] for k in z.files]
    return np.concatenate(parts),np.cumsum(list(map(len,parts)))[:-1]

def project(asset,pose,K,E):
    v,b=mesh(asset)
    out=np.zeros((len(pose),300),np.uint16)
    canvas=np.empty((240,320),np.uint8)
    for i,R in enumerate(Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()):
        w=(v@R.T+pose[i,:3])@E[:,:3].T+E[:,3]
        if w[:,2].min()<=.005:continue
        uv=(w@K.T)[:,:2]/w[:,2:]
        if (uv.max(0)<0).any() or (uv.min(0)>[320,240]).any():continue
        canvas.fill(0)
        for part in np.split(np.rint((uv-.5)*16).astype('i'),b):
            cv2.fillConvexPoly(canvas,cv2.convexHull(part),1,shift=4)
        out[i]=canvas.reshape(15,16,20,16).sum((1,3)).ravel()
    return out

def key(r):
    return r['task']+'__'+str(r['episode_index'])

if __name__=='__main__':
    rows=[r for r in map(json.loads,(data/'metadata_velocity.jsonl').read_text().splitlines()) if r['split']=='train']
    assert len(rows)==480 and {key(r) for r in rows}=={k for k,v in index.items() if v['split']=='train'}
    probe='--probe' in sys.argv
    if probe:rows=[max((r for r in rows if r['task']==t),key=lambda r:r['raw_length']) for t in sorted({r['task'] for r in rows})]
    targets={}
    for r in rows:
        k=key(r)
        it=index[k]
        with np.load(data/r['reward']) as z:
            K=z['K'];E=z['E']
            assert np.allclose(E,[[1,0,0,.032],[0,-.8,-.6,.45],[0,.6,-.8,1.35]],atol=.0001),E
            mask=project(it['asset'],z['object_pose'][:,0],K,E)
            visible=z['object_pixels'][:,0]>0
            mask[~visible]=0
            assert mask.shape==(it['length'],300) and mask.max()>0,k
        if probe:
            with np.load(forecast/(k+'.npz')) as f:
                ref=np.unpackbits(f['packed'][:8],axis=2).reshape(8,15,16,20,16).sum((2,4)).reshape(8,300)
                match=project(it['asset'],f['pose'][:8],K,E)
                print(k,K[0],int(visible.sum()),'D2 pixel count diff',abs(ref.astype(int)-match).sum())
                assert np.allclose(match,ref,atol=2)
        targets[k]=mask
    if not probe:
        with dest.open('xb') as f:np.savez_compressed(f,**targets)
    print('labels',len(targets),'frames',sum(map(len,targets.values())),'peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
