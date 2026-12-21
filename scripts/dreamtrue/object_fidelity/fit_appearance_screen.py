"""Fit on native rollouts and calibrate only on unseen scene pairs from the training split.
Controlled faults are reported separately and never counted as genuine failures.
"""
from pathlib import Path as P
from rgb_io import rows,key,sha
import os,sys,time,json,math,cv2,numpy as np
from scipy.stats import rankdata
cv2.setNumThreads(1)
p=P(os.environ['mem']);folder=P(os.environ['mc'])/'gate_descriptors'
def load():
    data={}
    for split in ('fit','dev'):
        taskkeys=sorted(rows(split),key=key)
        for step in (['4000']if split=='fit'else['4000','3000']):
            files=[r for r in taskkeys if(folder/(split+'_'+step+'_'+key(r)+'.npz')).is_file()]
            assert all(r['split']=='train' for r in files)
            assert len(files)==(96 if split=='fit'else 48),(split,step,len(files))
            rs=set()
            for kind in sorted(set(t['task']for t in files)):
                paired=sorted({r['pair']for r in files if r['task']==kind})
                rs.update(paired[-2:])
            for r in files:
                group=('cal'if r['pair']in rs else 'learn')if split=='fit'else split+step
                t=folder/(split+'_'+step+'_'+key(r)+'.npz')
                with np.load(t)as a:
                    x=a['x'];y=a['y'];turn=a['turn'];ctrl=a['controls'];ix=a['idx']
                data.setdefault(group,[]).append((key(r),x[1:],y[1:],turn[1:],ctrl,x[ix]))
    out={}
    for group,d in data.items():
        out[group]=dict(names=[r[0]for r in d],x=np.vstack([r[1]for r in d]),y=np.vstack([r[2]for r in d]),
            turn=np.concatenate([r[3]for r in d]),ctrl=np.concatenate([r[4]for r in d],axis=1),orig=np.vstack([r[5]for r in d]))
    assert set(out['learn']['names']).isdisjoint(out['cal']['names']+out['dev4000']['names'])
    return out
def fit(x,y,path,dry):
    cv2.setRNGSeed(21679)
    tree=cv2.ml.RTrees_create()
    tree.setMaxDepth(13)
    tree.setMinSampleCount(12)
    tree.setActiveVarCount(16)
    tree.setRegressionAccuracy(.00001)
    tree.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,18 if dry else 170,0))
    assert tree.train(x.astype('f'),cv2.ml.ROW_SAMPLE,y.astype('f'))
    tree.save(str(path))
    return tree
def summary(score,y,turn,cut):
    neg=y[:,0]<=.60
    vis=neg&(y[:,5]>=.60)&(y[:,7]>=128)
    pos=y[:,0]>=.82
    err=score<cut
    def r(a):
        n=int((a&err).sum());d=int(a.sum())
        return [n,d,round(n/d,4)if d else None]
    a=neg.sum()
    area=(rankdata(-score)[neg].sum()-a*(a+1)/2)/max(1,a*(len(y)-a))
    return dict(roc=round(float(area),4),poor=r(neg),damaged_visible=r(vis),clear=r(pos),turned=r(pos&turn),occluded=r(y[:,5]<.42))
def main():
    dry=sys.argv[1]=='probe';st=time.monotonic()
    sets=load()
    tags='appearance_guard'+('_probe'if dry else '')
    t=sets['learn']
    print({k:(len(s['names']),len(s['x']),s['ctrl'].shape[1])for k,s in sets.items()})
    # Genuine C label includes visibility, retained contrast and registered shape fidelity.
    # Synthetic faults apply only to separate visual-quality labels.
    q=fit(t['x'],t['y'][:,0],p/(tags+'_quality.xml'),dry)
    corrupt=t['ctrl'].reshape(-1,t['x'].shape[1])
    select=t['y'][:,0]>=.75
    vals=np.vstack([t['x'][select],corrupt])
    label=np.r_[np.ones(select.sum()),np.zeros(len(corrupt))]
    robust=fit(vals,label,p/(tags+'_texture.xml'),dry)
    def go(x):
        return np.c_[q.predict(x)[1],robust.predict(x)[1]]
    def score(v,k):
        if k=='genuine':return v[:,0]
        return v[:,0]*(.24+.76*np.clip(v[:,1]*1.25,0.,1.))
    doc=dict(source=sha(P(__file__)),fit=t['names'],cal=sets['cal']['names'],results={})
    cal=sets['cal']
    for mode in ['genuine','mixed']:
        good=(cal['y'][:,0]>=.82)
        sc=score(go(cal['x']),mode)
        cut=float(np.quantile(sc[good],.05))
        if sum(good&cal['turn'])>=8:cut=min(cut,float(np.quantile(sc[good&cal['turn']],.08)))
        res=dict(cut=cut)
        for part,d in sets.items():
            v=go(d['x'])
            record=summary(score(v,mode),d['y'],d['turn'],cut)
            controls=[d['orig'],*list(d['ctrl'])]
            test=np.array([score(go(x),mode)<cut for x in controls])
            record['artificial']=dict(original_blur_warp_copy=[int(a.sum())for a in test],n=test.shape[1])
            res[part]=record
            if part.startswith('dev'):print(mode,part,round(cut,4),record)
        doc['results'][mode]=res
    (p/(tags+'.json')).write_text(json.dumps(doc,indent=2))
    print('elapsed',round(time.monotonic()-st,2))
if __name__=='__main__':main()
