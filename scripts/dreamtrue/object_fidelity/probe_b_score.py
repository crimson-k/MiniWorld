"""Probe camera-frame displacement from initial centre and rotation relative to frame 0.
Only the training split fits coefficients. Hyperparameters and layer/step are chosen using dev.
No decoded image or GT location enters the probe. Archived B/GT visual tracks for analysis only.
"""
from probe_b_targets import *
import torch
from collections import defaultdict
# Motion readout. GT is used for fitting and scoring only, not feature construction.
import numpy as np
import torch
def ridge(fit,dev,test,device):
    # Common fixed spatial pooling, no task-dependent conditioning. Select ridge on dev only.
    x,y=fit
    x=torch.as_tensor(x,dtype=torch.float32,device=device)
    y=torch.as_tensor(y,dtype=torch.float32,device=device)
    x0=x.mean(0)
    s=x.std(0).clamp_min(.0001)
    x=(x-x0)/s
    y0=y.mean(0)
    cov=x.T@x/len(y)
    rhs=x.T@(y-y0)/len(y)
    xdev=(torch.as_tensor(dev[0],dtype=torch.float32,device=device)-x0)/s
    xtest=(torch.as_tensor(test[0],dtype=torch.float32,device=device)-x0)/s
    devy=torch.as_tensor(dev[1],dtype=torch.float32,device=device)
    err=[];ws=[]
    for a in [.001,.01,.1,1.,10.,100.]:
        w=torch.linalg.solve(cov+torch.eye(len(cov),device=device)*a,rhs)
        yh=xdev@w+y0
        err.append(((yh-devy)**2).mean(0))
        ws.append(w)
    sel=torch.stack(err).argmin(0)
    w=torch.stack(ws)[sel,:,torch.arange(len(sel),device=device)].T
    return (xtest@w+y0).cpu().numpy(),(xdev@w+y0).cpu().numpy(),sel.cpu().numpy()

def rot(p):
    a,b=p[:,3:6],p[:,6:9]
    a=a/norm(a)[:,None].clip(1e-8)
    b=b-(a*b).sum(-1,keepdims=True)*a
    b=b/norm(b)[:,None].clip(1e-8)
    return np.stack((a,b,np.cross(a,b)),-1)
def angle(p,q):
    return np.degrees(np.arccos((((p*q).sum((-2,-1))-1)*.5).clip(-1,1)))
def actions(r,n):
    a=arm_frames(r,np.arange(n+1)*4).reshape(n+1,-1)
    j=np.arange(1,n+1)
    return np.concatenate([a[np.maximum(0,j-k)]for k in [0,1,2,4,8,16,32]]+[a[:1].repeat(n,0)],1)
def read(r):
    n=(r['raw_length']-1)//4
    with np.load(K/(key(r)+'.npz')) as f:
        x,y,z=f['features'],f['noisy'],f['clean']
        assert x.shape==(7,7,n,1952) and z.shape[0]==n+1 and y.shape[1]==n
    return x.reshape(49,n,-1),np.concatenate([y,z[None,1:]],axis=0),np.c_[z[:1].repeat(n,0),actions(r,n)].astype('f2')
def packets(split):
    # Preallocate once to avoid a second full copy of all 49 taps in host memory.
    n=[(r['raw_length']-1)//4 for r in split]
    t=sum(n)
    group=np.repeat(np.arange(len(n)),n)
    target=(np.empty((49,t,1952),'f2'),np.empty((8,t,1248),'f2'),np.empty((t,1456),'f2'))
    i=0
    for r,c in zip(split,n):
        x,y,z=read(r)
        j=i+c
        target[0][:,i:j]=x;target[1][:,i:j]=y;target[2][i:j]=z
        i=j
    assert i==t
    return target,group
def select(batch,i):
    return batch[0][i] if i<49 else batch[1][i-49] if i<57 else batch[2]
labels=[f'L{l}_R{r}' for l in [4,8,12,16,20,24,28]for r in [1,4,8,12,16,20,24]]+['noise_'+str(r) for r in [1,4,8,12,16,20,24]]+['clean','input']
def ev(pred,y,groups):
    t=norm(pred[:,:3]-y[:,:3])*100
    ang=angle(rot(pred),rot(y))
    return np.asarray([[float(t[groups==j].mean()),float(ang[groups==j].mean())] for j in range(groups.max()+1)])
def evaluate(mode,dry=False):
    torch.set_num_threads(1)
    splits=json.loads((J/(mode+'_sets.json')).read_text())
    data={p:[r for r in sets[p] if key(r) in splits[p]]for p in sets}
    assert all(len(data[p])==len(splits[p]) for p in sets)
    if dry:
        data={p:sorted(v,key=lambda r:-r['raw_length'])[:2]for p,v in data.items()}
    splitsets=[{r['pair'] for r in vs} for vs in data.values()]
    assert len(set.union(*splitsets))==sum(map(len,splitsets))
    packs={p:packets(data[p]) for p in sets}
    targets={p:np.concatenate([gt(r)[0]for r in data[p]]) for p in ('fit','dev')}
    predictions=[];devscores=[];reg=[];weights=[]
    for i,tag in enumerate(labels):
        if dry and i not in [0,49,57]:continue
        x=[(select(packs[p][0],i),targets.get(p)) for p in ['fit','dev','test']]
        pred,dev,sel=ridge(*x,'cuda')
        devscores.append(ev(dev,targets['dev'],packs['dev'][1]).mean(0))
        predictions.append(pred);reg.append(sel)
    print('fit peak MiB',torch.cuda.max_memory_reserved()//1048576)
    if dry:
        assert np.isfinite(predictions).all()
        print('dry run dev',devscores);return
    devscores=np.array(devscores)
    pick=int(devscores[:49,0].argmin())
    pred=np.stack(predictions)
    assert np.isfinite(pred).all()
    print('dev choice',labels[pick],devscores[pick])
    np.savez(J/(mode+'_predictions.npz'),pred=pred,groups=packs['test'][1],keys=[key(r) for r in data['test']],devscores=devscores,labels=labels,pick=pick,reg=reg)
    report(mode)
def report(mode):
    a=np.load(J/(mode+'_predictions.npz'));pick=int(a['pick']);groups=a['groups']
    lookup={key(r):r for r in sets['test']}
    test=[lookup[k]for k in a['keys']]
    y=np.concatenate([gt(r)[0]for r in test])
    ids=[int(r['source_episode_index']) for r in test]
    pert=np.array([i>=920000 for i in ids])
    whole=np.array([ev(v,y,groups) for v in a['pred']])
    pairs=np.asarray([r['pair']for r in test])
    core={'pick':labels[pick],'dev':a['devscores'].tolist(),'test':whole.mean(1).tolist(),'pert':whole[:,pert].mean(1).tolist(),'npert':int(pert.sum()),'n':len(ids),'labels':labels,'video':whole.tolist(),'ids':ids,'pair':pairs.tolist()}
    print('TEST mean cm and degrees',[(labels[i],np.round(whole[i,pert].mean(0),3).tolist()) for i in [pick,49+pick%7,56,57]])
    pool=[];meta=[];by_case=[];evv=[];index=[]
    for j,r in enumerate(test):
        if not pert[j] or not (J/'observed'/(key(r)+'.npz')).exists():continue
        b,g,z,good,ok,hit,d,R,dr=cal(r)
        evv.extend(norm(g[ok]-z[ok]).tolist())
        index.append(ids[j])
        if not hit.any():continue
        h=np.flatnonzero(hit)
        v=a['pred'][:,groups==j,:3][:,hit]
        t=norm(v-z[hit])*100;gen=norm(v-b[hit])*100;diff=norm(z[hit]-b[hit])*100
        data=np.stack((t.mean(1),gen.mean(1),(t<gen).mean(1),np.full(len(v),diff.mean())),1)
        pool.append(data)
        clean_j=np.flatnonzero((pairs==pairs[j])&~pert)
        if len(clean_j):
            c=int(clean_j[0]);a0=y[groups==c,:3]
            u=np.minimum(h,len(a0)-1)
            pv=a['pred'][:,groups==c,:3][:,u]
            by_case.append(np.stack([norm((v-pv)-(z[h]-a0[u])).mean(1)*100,np.full(len(v),norm(z[h]-a0[u]).mean()*100)],1))
        meta.append(dict(id=ids[j],task=r['task'],frames=(4*(h+1)).tolist(),GT=z[h].tolist(),B=b[h].tolist(),ref=g[h].tolist(),probe=v[pick].tolist(),clean=v[56].tolist(),input=v[57].tolist(),noisy=v[49+pick%7].tolist(),stats=data.tolist()))
    print('observer scored',len(index),'perturbed clips;',len(pool),'with candidates')
    core.update(observed=index,events=meta)
    if pool:
        core['calib_median']=float(np.median(evv)*100)
        core['conflict']=np.mean(pool,0).tolist()
        if by_case:core['pair_errors']=np.mean(by_case,0).tolist()
        print('conflict',[(labels[i],np.round(core['conflict'][i],3).tolist())for i in [pick,49+pick%7,56,57]])
    (J/(mode+'_report.json')).write_text(json.dumps(core,allow_nan=False))
if __name__=='__main__':
    if 'score' in sys.argv:report(sys.argv[1])
    else:evaluate(sys.argv[1],'pilot' in sys.argv)

