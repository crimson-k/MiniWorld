"""Offline 3D material alignment audit. Predictions are complete before opening labels."""
from common import E,D,nframes,key,read_rows
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np,sys,os,json
root=Path(os.environ['runroot'])
def xy(p):return p[...,:2]/p[...,2:].clip(.1)*358.64218
def audit(tags):
    pool=read_rows('dev')
    for name in tags:
        res={t:[]for t in [0,1,4,12]}
        for r in pool:
            n=nframes(r)
            with np.load(D/r['reward'])as f:
                pose=f['object_pose'][:n,0]
                valid=f['object_pixels'][:n,0]>=128
            fore=np.load(root/name/(key(r)+'.npy'))
            pos=pose[:,:3]@E[:,:3].T+E[:,3]
            g=E[:,:3]@Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
            delta=g@g[0].T
            points=pos[:,None]+.034*np.concatenate([np.eye(3),-np.eye(3)])[None]@delta.transpose(0,2,1)
            cur=fore[:,:3]
            first=fore[0,3:6]
            R=fore[:,6:15].reshape(n,3,3)
            for span in res:
                j=np.arange(span,n)
                i=np.maximum(j-span,0)if span else j*0
                gt=points[j]
                pred=cur[j,None]+(points[i]-cur[i,None])@R[i]@R[j].transpose(0,2,1)
                criterion=np.linalg.norm(xy(points[i])-xy(gt),axis=-1).mean(1)>min(2.,max(.55,.55*span))
                good=valid[j]&valid[i]&criterion
                e=np.linalg.norm(xy(pred)-xy(gt),axis=-1).mean(1)
                res[span].extend(e[good].tolist())
        print(name)
        for n,x in res.items():
            x=np.asarray(x)
            print('lag',n,len(x),'p50,p90,within1px,within2px',np.round([np.median(x),np.quantile(x,.9),(x<=1.).mean(),(x<=2.).mean()],4))
if __name__=='__main__':audit(sys.argv[1:])

