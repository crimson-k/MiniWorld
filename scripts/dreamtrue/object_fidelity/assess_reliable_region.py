"""Negative controls for learned reliability from the same emitted view.
Only offline diagnosis uses target quality to select legible, visible examples.
"""
import math,json,os,sys,time
from pathlib import Path as P
from regional_reliability import *
from scipy.stats import rankdata
from appearance_screen import damage
from fit_reliable_region import dataset

def rankauc(s,y):
    if not np.any(y) or np.all(y):return None
    n=np.sum(y)
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
@torch.no_grad()
def assess(dry):
    torch.set_num_threads(1)
    model=loader()
    x,y,names=dataset('dev',dry)
    result={'episodes':len(names)}
    # Discrimination after controlling for foreground visibility.
    p=torch.cat([model(z).sigmoid()for z in x.split(16)])
    score=(.54*p[:,0]+.26*p[:,1]+.20*p[:,2])
    baseline=(score*x[:,3]).sum((1,2))/x[:,3].sum((1,2)).clamp_min(1.)
    prior=baseline[:,None,None].expand_as(score)
    for name,valid in [('all',y[:,3]>.6),('seen',(x[:,3]>.85)&(y[:,2]>.80))]:
        q=y[:,0]
        kept=valid&((q<.42)|(q>.76))
        a=(q>.76)[kept].numpy()
        if not np.any(a):continue
        b=score[kept].numpy()
        base=prior[kept].numpy()
        intra=[]
        for z,w,select in zip(score,q,kept):
            g=select&(w>.76);r=select&(w<.42)
            if g.sum()>=4 and r.sum()>=4:intra.append(float(z[g].mean()-z[r].mean()))
        def safe_mean(v):return float(v.mean())if len(v)else None
        result[name]=dict(n=len(b),clean=int(a.sum()),fault=int((~a).sum()),auc=rankauc(b,a),frame_auc=rankauc(base,a),
            visible_auc=rankauc(x[:,3][kept].numpy(),a),mean_clean=safe_mean(b[a]),mean_fault=safe_mean(b[~a]),
            mixed_groups=len(intra),local_above=int(np.count_nonzero(np.array(intra)>0)))
    return result
if __name__=='__main__':
    st=time.monotonic()
    val=assess(sys.argv[1]=='probe')
    print(val,'time',round(time.monotonic()-st,1))
    if sys.argv[1]=='run':
        with (home/'region_controlled.json').open('x')as f:json.dump(val,f,indent=2)
