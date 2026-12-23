"""Offline native solver regression. Never use reference rollout as a simulation input."""
import json,os,time,sys,resource,hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation
from d15_native import Rollout

root=Path(os.environ['PHYSX_FORECAST'])
src=json.loads(Path(os.environ['D15_SCENES']).read_text())
ref=json.loads((root/'index.json').read_text())['all']
cases=sorted([k for k,v in src.items() if v['split']=='test'],key=lambda k:-len(src[k]['cmd']))
assert len(cases)==120
focus=('920040','920044','920190','920196','920199')
def measure(inp):
    k,level=inp
    r=src[k]
    assert ref[k]['cmd']==r['cmd_sha'] and ref[k]['asset']==r['asset']
    sim=Rollout(r,level=level)
    poses=[sim.state()]
    while sim.frame<sim.n-1:
        part=sim.block()
        poses.extend(part)
    X=np.stack(poses[:sim.n])
    R=X[:,3:12].reshape(-1,3,3)
    p=X[:,:3]-R@sim.com
    target=root/(k+'.npz')
    assert hashlib.sha256(target.read_bytes()).hexdigest()==ref[k]['sha']
    with np.load(target)as f: P=f['pose']
    if level==0: P=np.repeat(P[:1],len(P),axis=0)
    assert len(p)==len(P) and np.isfinite(X).all()
    e=100*np.linalg.norm(p-P[:,:3],axis=1)
    a=np.degrees((Rotation.from_matrix(R)*Rotation.from_quat(P[:,[4,5,6,3]]).inv()).magnitude())
    return dict(key=k,level=level,n=len(P),mean=e.mean(),peak=e.max(),angle=a.mean(),max_angle=a.max(),contactless30=e[:30].max(),start=e[0])
if __name__=='__main__':
    trial='--probe' in sys.argv
    t=time.time()
    batch=[(k,j) for j in (0,1,2,3)for k in cases if j!=0 or k.startswith('beat_block_hammer')]
    if trial:batch=[(k,3)for k in cases[:6]+[k for k in cases if k.endswith(focus)]]
    with Pool(6)as pool:results=list(pool.imap(measure,batch))
    for j in (0,1,2,3):
        group=[r for r in results if r['level']==j]
        if not group:continue
        print(j,len(group),'mean_cm,deg',*[float(np.mean([x[q]for x in group])) for q in ('mean','angle')],'max_cm,deg,first30cm,initialcm',*[float(max(x[q]for x in group)) for q in ('peak','max_angle','contactless30','start')])
    for x in results:
        if x['level']==3 and x['key'].endswith(focus):print(x['key'],x['peak'],x['max_angle'])
    print(time.time()-t,'seconds',*[resource.getrusage(z).ru_maxrss//1024 for z in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]],'MiB')
    if not trial:
        with (Path(os.environ['dwork'])/'postsolve_validation.json').open('x')as f:json.dump(results,f,allow_nan=False)
