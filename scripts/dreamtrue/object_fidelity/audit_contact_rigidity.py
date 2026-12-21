"""Training-only diagnostics of whether no-slip motion is a useful physical prior.
All pose labels are used to quantify residuals, never as features at deployment.
"""
from hand_response import commands,tracked,E,D,Rotation,key,length
from prepare_surface_labels import train_examples,root
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,numpy as np,time
def uv(p):
    return p[...,:2]/p[...,2:].clip(.08)*358.64218
def example(r):
    assert r['split']=='train'
    q,tr=commands(r);n=length(r)
    with np.load(root/'servo_fit'/(key(r)+'.npz'))as f:
        xf,jaws=tracked(tr,q[:,:,6],f['residual'])
    with np.load(D/r['reward'])as f:
        pose=f['object_pose'][:n,0].astype(float)
        assert np.max(abs(f['E']-E))<1.e-5
    rot=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
    points=pose[:,None,:3]+.034*(np.concatenate([np.eye(3),-np.eye(3)])[None]@rot.transpose(0,2,1))
    transform=xf[:,:,6:9].reshape(n,6,3,4)
    a=transform[...,:3]
    p=transform[...,3]
    each=[]
    for delta in [1,4,12,30]:
        start=points[:-delta]
        current=points[delta:]
        truth=uv(current@E[:,:3].T+E[:,3])
        initial=uv(start@E[:,:3].T+E[:,3])
        R=a[delta:]@a[:-delta].swapaxes(-1,-2)
        attached=p[delta:,:,None]+(start[:,None]-p[:-delta,:,None])@R.transpose(0,1,3,2)
        projected=uv(attached@E[:,:3].T+E[:,3])
        base=np.linalg.norm(initial-truth,axis=-1).mean(1)
        cost=np.linalg.norm(projected-truth[:,None],axis=-1).mean(2)
        palm=cost[:,[0,3]].min(1)
        valid=np.linalg.norm(p[:-delta]+.082*a[:-delta,:,:,0]-pose[:-delta,None,:3],axis=2)<.146
        best=np.where(valid,cost,9999.).min(1)
        each.append(np.c_[np.full(len(cost),delta),base,np.minimum(palm,base),np.minimum(best,base)])
    return np.concatenate(each)
def run(probe):
    work=sorted(train_examples(),key=length,reverse=True)
    assert len(work)==432
    t=time.monotonic()
    with ThreadPoolExecutor(3)as ex:
        output=list(ex.map(example,work[:8 if probe else 432]))
    allrows=[]
    for tag in ['all']+sorted(set(r['task']for r in work[:len(output)])):
        values=np.concatenate([o for o,r in zip(output,work)if tag=='all'or tag==r['task']])
        for i in [1,4,12,30]:
            choose=(values[:,0]==i)&(values[:,1]>min(.55*i,2.))
            if not np.any(choose):continue
            m=values[choose]
            stat=[tag,i,len(m),np.median(m[:,1]),np.median(m[:,2]),np.median(m[:,3]),np.percentile(m[:,3],90),np.mean(m[:,3]<=1),np.mean(m[:,3]<=2)]
            allrows.append(stat)
            if tag=='all'or i==12:print(tag,i,*np.round(stat[2:],4))
    print('sec',round(time.monotonic()-t,2))
    if not probe:
        with (P(os.environ['runroot'])/'fitting_rigid_response.json').open('x')as f:json.dump(allrows,f)
if __name__=='__main__':run('--probe'in sys.argv)

