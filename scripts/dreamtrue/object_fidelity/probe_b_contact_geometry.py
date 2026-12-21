"""Offline diagnosis of *initial* command/object geometry at first contact.
No measured robot or object trajectory enters the forecast. Compute the
distances first, validate them with training contact annotations separately.
"""
import os,sys,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from rgb_io import FK,key,rows,sha,D,manifest
from common import E,K
home=Path(os.environ['cause'])
def initial(row):
    with np.load(home/'initial'/(key(row)+'.npz'))as z:
        m=z['prob'][0]>.5
        v,u=np.nonzero(m)
        uv=np.stack([u+z['top'][0]+.5,v+z['top'][1]+.5,np.ones(len(u))],1)
        rays=uv@np.linalg.inv(K).T
        near=z['near'][m]
        far=z['far'][m]
        base=z['location']
    orig=(base-E[:,3])@E[:,:3]
    bottom=(.741-1.35)/(rays@E[:,:3])[:,2]
    return rays,near,far,bottom,orig
def fk(r):
    assert sha(D/r['action'])==manifest['actions'][key(r)+'.npy']
    with np.load(FK.parent/'fk'/(key(r)+'.npz')) as z:
        q=z['xf'][:,:,7:9]
    return q
def finger_sets():
    t=np.load(FK.parent/'tri.npy',mmap_mode='r')
    rng=np.random.default_rng(31139)
    points=[]
    for idx in (7,8):
        p=t[t[:,15]==idx,:9].reshape(-1,3,3)
        areas=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=-1)
        p=p[rng.choice(len(p),256,p=areas/areas.sum())]
        xyz=(p*rng.dirichlet(np.ones(3),size=len(p))[:,:,None]).sum(1)
        points.append(xyz.astype('f'))
    return np.stack(points,0)
def measure(r,points):
    q=fk(r)
    fingers=points@q[...,:3].swapaxes(-1,-2)+q[...,3][...,None,:]
    rays,near,far,bottom,origin=initial(r)
    # Nearest point on each finger at the starting view. The table clips the far ray.
    front=((rays*near[:,None]-E[:,3])@E[:,:3])
    back=((rays*bottom[:,None]-E[:,3])@E[:,:3])
    candidates={}
    for a in [1.,.80,.62,.42,.23,.05]:
        surf=front*a+back*(1.-a)
        surf=surf[np.logical_and(surf[:,2]>.738,surf[:,2]<1.0)]
        if not len(surf):surf=back
        grid=cKDTree(surf)
        lower=np.maximum(np.maximum(fingers-surf.max(0),surf.min(0)-fingers),0)
        valid=np.sum(lower**2,axis=-1)<.065**2
        dist=np.full(valid.shape,.065,'f')
        dist[valid]=grid.query(fingers[valid],k=1,distance_upper_bound=.065)[0].clip(0,.065)
        candidates[str(a)]=dist.min(axis=(-1,-2,-3))
    return candidates
def main(split,limit=None):
    assert split in ('fit','dev')
    labels={key(r):D/r['reward']for r in map(json.loads,(Path(os.environ['ex'])/(split+'.jsonl')).read_text().splitlines())}
    fingers=finger_sets()
    info={}
    for r in rows(split)[:limit]:
        d=measure(r,fingers)
        # Offline only after the prediction is made.
        with np.load(labels[key(r)])as f:
            a=f['gripper_contact_count'][:,0].max(1)>0
        n=a.argmax()if a.any()else -1
        for k,v in d.items():
            found=1000*(v[max(0,n-2):n+3].min()if n>=0 else v.min())
            before=1000*(v[:n-10].min() if n>11 else v.min())
            for tag in (r['task'],'combined'):
                info.setdefault(tag,{}).setdefault(k,[]).append([int(n>=0),found,before])
    for task,row in sorted(info.items()):
        p=[]
        for k,x in row.items():
            hit,ds,before=np.array(x).T
            s=hit>0
            if not np.any(s):continue
            p.append([k,*np.round(np.percentile(ds[s],[50,90]),1).tolist(),int(np.sum(ds[s]<8)),int(np.sum(before<8))])
        print(task,int(sum(s)),len(x),'median/p90 (mm) and # within 8mm for hits/early',p)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
