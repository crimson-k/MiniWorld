import numpy as np,json,os
from pathlib import Path
T=Path(os.environ['dtmp'])
rows=json.load(open(T/'audit2_episodes.json'))
def norm(x):return np.linalg.norm(x,axis=-1)
def summary(x):
    a=np.array(x,float)
    return dict(n=len(a),median=float(np.median(a)),mean=float(a.mean()),p90=float(np.quantile(a,.9)),maximum=float(a.max()))
def evaluate(prefix):
    take={'all':[], 'moving':[], 'before_motion':[], 'moving_depth':[], 'moving_xy':[], 'rel':[], 'rel_active':[], 'rel_quiet':[], 'rel_moving':[], 'grip':[], 'partial':[], 'clear':[], 'highocc':[], 'before_depth':[], 'during_motion':[], 'atrest':[]}
    cos=np.zeros(3)
    for i,(r,s)in enumerate(rows):
        p=np.load(T/f'audit_{i}.npz')
        x=np.load(T/f'recover{i}.npz')
        sub=[0,x['j'].item()+1]
        q=x['p'][:,sub]
        v=p['mask']&x['ok'][:,sub]
        if prefix=='raw':
            q=np.median(p['xyz'][...,:3].reshape(32,2,9,3),2)
            q=q*(p['world'][0,0,2]/q[0,0,2])
        w=p['world']
        active=norm(np.diff(w[:,0],axis=0))>.002
        vo=v[1:,0]&v[:-1,0];vh=v[1:,1]&v[:-1,1]
        e=np.diff(q-w,axis=0)*100
        roll=norm(e[:,0])
        rel=norm(e[:,0]-e[:,1])
        t=vo&active;ra=t&vh
        u=np.diff(q[:,0],axis=0)[t];b=np.diff(w[:,0],axis=0)[t]
        cos+=np.array([(u*b).sum(),(u**2).sum(),(b**2).sum()])
        for key,err,msk in [('all',roll,vo),('moving',roll,t),('moving_depth',abs(e[:,0,2]),t),('moving_xy',norm(e[:,0,:2]),t),('rel',rel,vo&vh),('rel_moving',rel,ra),('atrest',roll,vo&~active)]:
            take[key].extend(err[msk].tolist())
    return {k:summary(v)for k,v in take.items()if len(v)}|{'pooled_cosine':float(cos[0]/np.sqrt(cos[1]*cos[2]))}
res={}
for p in ['raw','recover']:
 v=evaluate(p)
 res[p]=v
 print(p,'pooled',round(v['pooled_cosine'],4))
 for k,m in v.items():
    if type(m)==dict:print(k,*(round(val,3) for val in m.values()))
(T/'active_metrics.json').write_text(json.dumps(res,indent=2)+'\n')
