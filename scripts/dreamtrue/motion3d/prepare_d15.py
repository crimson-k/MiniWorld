"""Prepare the 24 static collision templates for D1.5. No trajectories or labels."""
import os,json
from pathlib import Path
import numpy as np
from robotwin_physx import scene_base,asset,sapien
from robotwin_surface_law import local_vertices

def sample(x,n):
    d=np.full(len(x),np.inf)
    j=np.linalg.norm(x-x.mean(0),axis=1).argmax()
    out=[]
    for _ in range(n):
        out.append(x[j])
        d=np.minimum(d,((x-x[j])**2).sum(-1))
        j=d.argmax()
    return np.asarray(out)

if __name__=='__main__':
    items=sorted({r['asset'] for r in json.loads((Path(os.environ['PHYSX_FORECAST'])/'index.json').read_text())['all'].values()})
    table={}
    scene=scene_base()
    for i,k in enumerate(items):
        body,r=asset(scene,k,sapien.Pose([i,0,1]))
        r.mass=.001 if k.startswith('020_hammer/') else .01
        tf=r.cmass_local_pose.to_transformation_matrix()
        R=tf[:3,:3]
        com=tf[:3,3]
        inertia=R@np.diag(r.inertia)@R.T
        pts=sample(local_vertices(r)-com,128)
        row=np.r_[com,r.mass,inertia.ravel(),pts.ravel()].astype('f')
        assert len(row)==397 and np.isfinite(row).all() and np.linalg.eigvalsh(inertia).min()>0
        table[k]=row
        print(k,com,r.mass,r.inertia)
    assert len(table)==24
    with (Path(os.environ['dwork'])/'collision_templates.npz').open('xb') as f:
        np.savez(f,**table)

