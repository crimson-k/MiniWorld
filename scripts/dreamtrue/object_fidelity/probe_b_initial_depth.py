"""Calibrate first-view surface depth using training-only first-touch timing.
Scoring includes false proximity before first touch and clips with no contact.
At inference the depth correction is a function of initial image features only.
No object index, task, robot motion, episode index, or measured state enters it.
"""
import os,json,argparse,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from probe_b_contact_geometry import home,initial,fk,finger_sets,key,rows,D,E,K
levels=np.array([.28,.40,.50,.60,.70,.80,.9,1.,1.10,1.20],dtype='f')
def features(ray,near,far,bottom,origin):
    xyz=(ray*near[:,None]-E[:,3])@E[:,:3]
    h=xyz[:,2]-.741
    ctr=xyz.mean(0)
    p=ray[:,:2]
    spec=np.linalg.eigvalsh(np.cov(p.T))
    lab=np.concatenate((np.percentile(h,[5,25,50,75,95]),np.percentile(far-near,[10,50,90]),
        p.mean(0),p.std(0),np.sqrt(spec.clip(0)),ctr-origin,np.ptp(xyz,axis=0),
        [origin[2],np.log1p(len(p))]))
    return lab.astype('f')
def scale(inputs,fit):
    w=np.clip((features(*inputs)-fit['mean'])/fit['std'],-4,4)
    # Soft, regularized score prediction. Only pooled fit-set weights are loaded.
    values=np.r_[1.,w,w**2]@fit['coef']
    logits=4*values.clip(-1.5,1.5)
    p=np.exp(logits-logits.max())
    return float(np.dot(p/p.sum(),levels))
def cloud(inputs,k):
    rays,near,far,bottom,origin=inputs
    depth=bottom+np.minimum(near-bottom,-.0005)*k
    return ((rays*depth[:,None]-E[:,3])@E[:,:3]).astype('f')
def distances(r,info,points):
    xf=fk(r)
    fingers=(points@xf[...,:3].swapaxes(-1,-2)+xf[...,3][...,None,:]).reshape(len(xf),-1,3)
    out=np.full((len(levels),len(xf)),.065,np.float32)
    for z,k in enumerate(levels):
        s=cloud(info,k)
        tree=cKDTree(s)
        lower=np.maximum(np.maximum(fingers-s.max(0),s.min(0)-fingers),0)
        ix=np.nonzero(np.sum(lower**2,axis=-1)<.055**2)
        if not len(ix[0]):continue
        dist=tree.query(fingers[ix],k=1,distance_upper_bound=.055)[0]
        np.minimum.at(out[z],ix[0],dist)
    return out
def table(part,ids,trial):
    dst=home/'depth_probe'/part;dst.mkdir(exist_ok=True,parents=True)
    assert part in ('fit','dev')
    labels={key(r):D/r['reward']for r in map(json.loads,(Path(os.environ['ex'])/(part+'.jsonl')).read_text().splitlines())}
    fingers=finger_sets()[:,::2]
    subset=rows(part)[ids[0]::ids[1]]
    tick=time.monotonic()
    if trial:subset=[max(subset,key=lambda r:r['raw_length'])]
    for j,r in enumerate(subset):
        f=dst/(key(r)+'.npz')
        if f.exists():continue
        info=initial(r);x=features(*info);d=distances(r,info,fingers)
        # Train contact data is a loss target, never a predictor input.
        with np.load(labels[key(r)])as z:has=z['gripper_contact_count'][:,0].max(1)>0
        i=int(has.argmax())if has.any()else -1
        assert d.shape==(len(levels),len(has))
        assert np.isfinite(d).all() and np.isfinite(x).all()
        with f.open('xb')as fp:np.savez_compressed(fp,x=x,distances=d,index=i)
        if trial or j%40==39:print('saved',part,j+1,key(r),i,round(time.monotonic()-tick,2))
    print('complete',part,ids,len(subset),round(time.monotonic()-tick,2))
def gather(part):
    x=[];y=[];dist=[];early=[];hit=[]
    for r in rows(part):
        with np.load(home/'depth_probe'/part/(key(r)+'.npz'))as z:
            d=z['distances']*1000
            i=int(z['index']);x.append(z['x'])
        e=d[:,max(0,i-2):i+3].min(1) if i>=0 else d.min(1)
        b=d[:,:i-10].min(1) if i>10 else d.min(1)
        a=.75*np.exp(-(e/8.)**2)+.2*np.exp(-(e/18.)**2)if i>=0 else 0.
        c=np.exp(-(b/9.)**2)
        y.append(a-.9*c-.06*((levels-.9)/.5)**2)
        hit.append(i>=0);dist.append(e);early.append(b)
    return [np.array(a)for a in[x,y,dist,early,hit]]
def fit():
    x,y,*_=gather('fit')
    m=x.mean(0);s=x.std(0).clip(.001)
    z=np.clip((x-m)/s,-4,4)
    t=np.column_stack([np.ones(len(z)),z,z**2])
    coef=np.linalg.solve(t.T@t+np.eye(t.shape[1])*8.,t.T@y)
    path=home/'depth_probe'/'fit.npz'
    assert not path.exists()
    with path.open('xb')as f:np.savez(f,coef=coef,mean=m,std=s,train_examples=len(x))
    return dict(coef=coef,mean=m,std=s)
def check(model,part):
    x,y,d,b,h=gather(part)
    group=np.array([r['task']for r in rows(part)])
    q=np.array([scale(initial(r),model)for r in rows(part)])
    j=np.argmin(np.abs(q[:,None]-levels[None]),axis=1)
    for keyname in ['all']+sorted(set(group)):
        a=(group==keyname)if keyname!='all' else np.ones(len(x),bool)
        stats=[]
        for method in (np.full(len(j),7),j):
            idx=np.arange(len(j))
            dist=d[idx,method];eb=b[idx,method]
            stats.append([int(((dist<8)&a&h).sum()),int(((eb<8)&a).sum()),round(float(np.median(dist[a&h])),2)])
        print(keyname,'n,hits',int(a.sum()),int((a&h).sum()),'before/after',stats,'scale',round(float(q[a].mean()),3))
if __name__=='__main__':
    if sys.argv[1]=='cache':table(sys.argv[2],list(map(int,sys.argv[3:5])),'--trial'in sys.argv)
    elif sys.argv[1]=='fit':check(fit(),'fit')
    elif sys.argv[1]=='dev':
        with np.load(home/'depth_probe'/'fit.npz')as f:check(f,'dev')
    else:raise ValueError()
