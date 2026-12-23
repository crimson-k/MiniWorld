"""Native PhysX vs GT. Train split only. No fitted parameters or model updates."""
from pathlib import Path
import os,hashlib,json,sys,time,resource
import numpy as np
from scipy.spatial.transform import Rotation
from multiprocessing import Pool
from d15_native import Rollout
t0=time.time()
root=Path(os.environ['D15_GT'])
work=Path(os.environ['dwork'])
def key(r):return r['task']+'__'+str(r['episode_index'])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(Path(os.environ['D15_SCENES']))=='6995ce920c26d338ae144603f6ea5a91a742602ffac697df4577a348e48eb24f'
inputs={k:r for k,r in json.loads(Path(os.environ['D15_SCENES']).read_text()).items() if r['split']=='train'}
info={key(r):r for r in map(json.loads,(root/'metadata_velocity.jsonl').read_text().splitlines()) if r['split']=='train'}
assert len(info)==480 and set(inputs)==set(info)
def err(x,truth):
    p,R,v,w=np.split(x,[3,12,15],axis=-1)
    P,T,V,W=np.split(truth,[3,12,15],axis=-1)
    r=Rotation.from_matrix(R.reshape(-1,3,3))*Rotation.from_matrix(T.reshape(-1,3,3)).inv()
    measure=[p-P,r.as_rotvec(),v-V,w-W]
    vec=np.stack([np.linalg.norm(z,axis=1) for z in measure],1)
    above=np.stack([np.max(abs(z),axis=1)>m for z,m in zip(measure,[.01,.1,.1,1.])],1)
    mae=np.stack([abs(z).mean(1) for z in [p-P,R-T,v-V,w-W]],1)
    return np.concatenate([vec,above,mae],axis=1)
def one(item):
    k,start=item
    r=info[k];rec=inputs[k];n=r['raw_length']
    assert len(rec['cmd'])==n and r['physics_dt_s']==.048 and digest(root/r['velocity'])==r['velocity_sha256']
    with np.load(root/r['reward'])as z,np.load(root/r['velocity'])as u:
        assert np.array_equal(z['frame_ticks'],u['frame_ticks']) and np.all(np.diff(z['frame_ticks'])==12)
        pose=z['object_pose'][:,0]
        R=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
        gt=np.column_stack((u['object_com_position'][:,0],R.reshape(n,9),u['object_linear_velocity'][:,0],u['object_angular_velocity'][:,0]))
        touch=z['gripper_contact_count'][:,0].reshape(n,-1).sum(1)>0
    x=Rollout(rec)
    series=[x.state()]
    while x.frame<n-1:series.extend(x.block())
    full=np.array(series[:n])
    assert np.linalg.norm(gt[:,:3]-pose[:,:3]-R@x.com,axis=1).max()<3.e-6
    y=Rollout(rec)
    y.init_window(start,gt[start].astype('f').astype(float))
    m=min(124,n-start-1)
    window=np.concatenate([y.block()for _ in range((m+3)//4)])[:m].astype('f')
    a=err(full[1:],gt[1:])
    b=err(window,gt[start+1:start+m+1].astype('f'))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return k,start,a,b,touch[1:],touch[start+1:start+m+1]
def report(a):
    x=a[:,:4].copy()*[100,180/np.pi,100,1]
    l=a[:,8:12]/[.05,.3,.3,4]
    return dict(n=len(x),mean=x.mean(0).tolist(),p50=np.percentile(x,50,axis=0).tolist(),p90=np.percentile(x,90,axis=0).tolist(),p95=np.percentile(x,95,axis=0).tolist(),p99=np.percentile(x,99,axis=0).tolist(),max=x.max(0).tolist(),above_cap_pct=(a[:,4:8].mean(0)*100).tolist(),total_mae=l.mean(),scaled_mae=l.mean(0).tolist(),share_pct=(l.mean(0)/l.mean(0).sum()*100).tolist())
if __name__=='__main__':
    import random
    cfg=json.loads((work/'launch.json').read_text())
    seed=cfg['distributed']['shared_window_seed']
    jobs=[]
    for k,r in info.items():
        sk=f"{seed}:0:{r['task']}:{r['episode_index']}"
        jobs.append((k,random.Random(sk).randrange(max(1,r['raw_length']-124))))
    jobs.sort(key=lambda x:-info[x[0]]['raw_length'])
    trial='--probe' in sys.argv
    if trial:jobs=jobs[:12]
    out=[]
    with Pool(10)as p:
        for x in p.imap_unordered(one,jobs,chunksize=1):
            out.append(x)
            if len(out)%80==0:print(len(out),round(time.time()-t0,1),flush=True)
    out.sort(key=lambda z:z[0])
    result=dict(split='train',seed=seed,epoch=0,N=len(out),units=['cm','degrees','cm/s','rad/s'],windows={x[0]:x[1]for x in out})
    for j,name in [(2,'full'),(3,'window')]:
        a=np.concatenate([x[j] for x in out]);touch=np.concatenate([x[j+2]for x in out])
        result[name]={'all':report(a),'contact':report(a[touch]),'away':report(a[~touch])}
        result[name]['episode_average']=np.mean([report(x[j])['mean']for x in out],axis=0).tolist()
        print(name,len(a),result[name]['all']['mean'])
    print('elapsed',round(time.time()-t0,1),'peak MiB parent and max worker',*[resource.getrusage(z).ru_maxrss//1024 for z in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN]])
    if not trial:
        assert len(out)==480
        with (work/'physx_train_distribution.json').open('x')as f:json.dump(result,f,indent=1,allow_nan=False)
