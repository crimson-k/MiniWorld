"""Read GT poses separately from B inference. Translation relative to frame 0 and relative rotation."""
from probe_b_split import *
import numpy as np
from scipy.spatial.transform import Rotation
from appearance_fk import arm_frames
from common import E
def gt(r):
    n=(r['raw_length']-1)//4+1
    idx=np.arange(n)*4
    with np.load(D/r['reward']) as z:
        a=z['object_pose'][idx,0].astype('f')
        vis=z['object_pixels'][idx,0]>=128
    P=a[:,:3]@E[:,:3].T+E[:,3]
    R=E[:,:3]@Rotation.from_quat(a[:,[4,5,6,3]]).as_matrix()
    dR=R@R[0].T
    y=np.c_[P-P[0],dR[:,:,0],dR[:,:,1]]
    return y[1:].astype('f'),P[0],vis[1:],dR[1:]
def norm(q):return np.linalg.norm(q,axis=-1)
def cal(r):
    with np.load(J/'observed'/(key(r)+'.npz')) as f:
        b=f['video'][::4];g=f['reference'][::4];R=f['rot'][::4];Q=f['refrot'][::4]
    y,origin,ok,dr=gt(r)
    b=b[1:]-b[0];g=g[1:]-g[0];z=y[:,:3]
    good=ok&(norm(g-z)<.025)
    def uv(p):
        t=p+origin
        return 358.64218*t[:,:2]/t[:,2:]
    # These cutoffs screen candidates only. No cutoffs are used for overall errors.
    mismatch=norm(uv(b)-uv(z))
    cand=good&(mismatch>20)&(norm(z-b)>.045)
    neighbor=np.r_[False,cand[:-1]]|np.r_[cand[1:],False]
    return b,g,z,good,ok,cand&neighbor,mismatch,R[1:],dr
def candidates():
    top=[];err=[]
    for r in sets['test']:
        if not (J/'observed'/(key(r)+'.npz')).is_file():continue
        b,g,z,good,ok,cand,d,_,_=cal(r)
        err.extend(norm(g-z)[ok].tolist())
        if not cand.any() or r['source_episode_index']<920000: continue
        j=int((d*cand).argmax())
        top.append((int(cand.sum()),int(r['source_episode_index']),int(4*(j+1)),int(d[j]),np.rint(z[j]*100).astype(int).tolist(),np.rint(b[j]*100).astype(int).tolist()))
    print('GT calibration, groups and median cm',len(err),round(100*np.median(err),3))
    print('candidates',len(top),sorted(top,reverse=True)[:15])
if __name__=='__main__':candidates()

