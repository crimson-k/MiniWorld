"""Loose mathematical upper bound for full-frame same-index GT + adjacent-frame score.
For any unit feature p and observed unit target g, 1-S =
  (||p-g||^2/n + ||Dp||^2/(n-1))/4.
Dropping the unit constraint, the least squared error occurs at
(I + n/(n-1)*D.T D)^(-1)g. This is an upper bound, not a model score.
"""
import numpy as np, os, json, hashlib, statistics
from pathlib import Path
from score_paired_subject import SETTINGS,atomic
def bound(g):
    n=len(g); g=g.astype('float64'); g/=np.linalg.norm(g,axis=1)[:,None]
    d=np.diff(np.eye(n),axis=0)
    a=np.eye(n)+(n/(n-1))*(d.T@d)
    x=np.linalg.solve(a,g)
    gap=lambda y:.25*(np.square(y-g).sum()/n+np.square(np.diff(y,axis=0)).sum()/(n-1))
    gt=1-gap(g)
    upper=1-gap(x)
    assert gt<=upper+1.e-12 and upper<=1.0000001
    return upper,gt
if __name__=='__main__':
    root=Path(os.environ['pairout'])
    folder=root/'features'/hashlib.sha256(json.dumps(SETTINGS,sort_keys=True).encode()).hexdigest()[:16]
    gt=[x for x in json.loads((root/'base.json').read_text())['rows']if x['tag']=='GT']
    result=[]
    for x in gt:
        file=folder/(x['sha256']+'_'+str(x['frames'])+'.npz')
        g=np.load(file)['features']
        up,true=bound(g)
        assert abs(true-x['subject_consistency'])<1.e-9
        result.append(dict(task=x['task'],episode=x['episode'],upper=up,self_score=true))
    summary={k:statistics.fmean(v[k] for v in result) for k in ('upper','self_score')}
    atomic(root/'score_bounds.json',dict(rows=result,summary=summary))
    print(summary)

