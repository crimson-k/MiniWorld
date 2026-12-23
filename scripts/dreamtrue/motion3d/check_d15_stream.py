"""Null residual ablation via the production MiniWorld/PhysX process boundary."""
import json,os,resource,sys,time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from miniworld.d15_batch import NativeBatch
torch.set_num_threads(1)
t=time.time()
inputs=json.loads(Path(os.environ['D15_SCENES']).read_text())
ref=Path(os.environ['PHYSX_FORECAST'])
with np.load(os.environ['D15_ASSETS'])as f:bank=dict(f)
cases=sorted([k for k,v in inputs.items() if v['split']=='test'],key=lambda k:-len(inputs[k]['cmd']))
trial='--probe' in sys.argv
if trial:cases=cases[:2]
results=[]
api=NativeBatch()
for k in cases:
 n=len(inputs[k]['cmd'])
 seed=api.reset([k],[0],[None],'cpu')
 old=seed
 series=[seed]
 # First context frame + one future time group. Later chunks have 2 groups.
 offset=0
 while offset<n-1:
    preview=api.step('preview',offset,old)
    if offset and offset+4<n-1:
        api.step('more',offset+4,preview[:,-1]+.00001)
    y=api.step('commit',offset,old)
    assert torch.equal(y,preview)
    series.append(y[0])
    if offset and offset+4<n-1:
        y=api.step('more',offset+4,y[:,-1])
        series.append(y[0])
        offset+=4
    old=y[:,-1]
    api.finish(old)
    offset+=4
 X=torch.cat(series)[:n].numpy()
 R=X[:,3:12].reshape(-1,3,3)
 p=X[:,:3]-R@bank[inputs[k]['asset']][:3]
 with np.load(ref/(k+'.npz'))as z:P=z['pose']
 assert len(p)==len(P)==n and np.isfinite(X).all()
 e=100*np.linalg.norm(p-P[:,:3],axis=1)
 a=np.degrees((Rotation.from_matrix(R)*Rotation.from_quat(P[:,[4,5,6,3]]).inv()).magnitude())
 results.append(dict(key=k,frames=n,cm=e.mean(),deg=a.mean(),max_cm=e.max(),max_deg=a.max()))
 if len(results)%20==0:print(len(results),'elapsed_s',time.time()-t,flush=True)
api.close()
print('mean cm, deg',np.mean([r['cm']for r in results]),np.mean([r['deg']for r in results]),'max cm,deg',max(r['max_cm'] for r in results),max(r['max_deg'] for r in results))
print('elapsed_s',time.time()-t,'peak RSS MiB',*[resource.getrusage(z).ru_maxrss//1024 for z in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]])
if not trial:
 assert len(results)==120 and sum(r['frames']for r in results)==23729
 with (Path(os.environ['dwork'])/'stream_validation.json').open('x')as f:json.dump(results,f)
 assert np.mean([r['cm']for r in results])<=.1 and np.mean([r['deg']for r in results])<=1 and max(r['max_cm']for r in results)<=.5
 print('PASS',flush=True)
