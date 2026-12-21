"""Post-hoc B4000 comparison of two controllers on the same frames and tracks.
This compares complete controllers, not intrinsic importance of their layers.
"""
from probe_b_causal_score import *
from probe_b_causal_all60 import safe
from probe_b_split import sets
from probe_b_targets import gt,norm
from collections import defaultdict
import argparse
def collect(r,labels):
    d={}
    for t in labels:
        f=out/t/(key(r)+'.json')
        if not f.is_file():return None
        q=json.loads(f.read_text())
        a=np.array(q['area0']);b=np.array(q['area'])
        v=np.array([[m if m is not None else [np.nan]*5 for m in line] for line in q['tracks']],float)
        ok=(a>60)&(b>60)&(b/a.clip(1)<2)&(b/a.clip(1)>.5)&np.isfinite(v[:,0,0])
        f=out/'reliability'/t[:-1]/(key(r)+'.json')
        if not f.is_file():return None
        x=json.loads(f.read_text())[t[-1]]
        with np.load(out/t/(key(r)+'.npz')) as z:
            change=z['track'][...,0].astype(float)
            scale=z['track'][...,1].astype(float)
        assert len(change)==len(scale) and np.all(scale>0)
        d[t]=dict(x=v[:,0,0],y=v[:,0,1],ok=ok,arm=v[:,1,2],jaw=v[:,2,2],ctr=np.array(q['mask_x'])[:,0],
             shape=np.array(x['shape'],float),texture=np.array(x['sim'],float),intensity=float(np.linalg.norm(change)/np.linalg.norm(scale)))
    n=len(a)
    valid=np.logical_and.reduce([v['ok'] for v in d.values()])
    final=np.arange(n)>=.65*n;common=valid&final
    deltas,origin,vis,_=gt(r)
    max_cm=100*float(norm(deltas[:,:3]).max())
    row=dict(id=r['episode_index'],task=r['task'],frames=n,eligible=int(final.sum()),common=int(common.sum()),motion_max_cm=max_cm)
    if not common.any():return row
    for t in sorted(set(t[:-1]for t in d)):
        a=d[t+'p'];b=d[t+'n']
        def agg(k,fun=min,sel=common):
            p,q=safe(a[k][sel]),safe(b[k][sel])
            return fun(p,q) if p is not None and q is not None else None
        row[t]=dict(dx=safe((a['x']-b['x'])[common]),dy=safe(abs(a['y']-b['y'])[common]),center=safe((a['ctr']-b['ctr'])[common]),
            arm=agg('arm',max,final),jaw=agg('jaw',max,final),shape=agg('shape'),texture=agg('texture'),intensity=.5*(a['intensity']+b['intensity']))
    if 'xh18r' in row and 'live24r'in row:
        row['difference']=(row['xh18']['dx']-row['xh18r']['dx'])-(row['live24']['dx']-row['live24r']['dx'])
    return row
def metrics(group,tags):
    main=[r for r in group if r['common']]
    if not main:return {}
    what=dict(total=len(group),measured=len(main),common=sum(x['common']for x in main),eligible=sum(x['eligible']for x in group))
    for tag in tags:
        what[tag]={k:safe([x[tag][k]for x in main])for k in main[0][tag]}
        what[tag]['gt1']=sum(r[tag]['dx']>1 for r in main)
    if 'difference'in main[0]:
        split=defaultdict(list)
        for r in main:split[r['task']].append(r['difference'])
        rng=np.random.default_rng(2418)
        boots=np.concatenate([rng.choice(v,(10000,len(v)))for v in split.values()],1).mean(1)
        what['paired']=safe([r['difference']for r in main])
        what['ci95']=np.quantile(boots,[.025,.975]).tolist()
    return what
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--save',action='store_true');ap.add_argument('--early',action='store_true')
    a=ap.parse_args();assert not (a.save and a.early)
    tags=['live24','xh18']+([]if a.early else ['live24r','xh18r'])
    obs=[collect(r,[t+s for t in tags for s in 'pn'])for r in sets['test'] if r['trajectory_kind']=='perturbed']
    rows=[r for r in obs if r]
    assert len(obs)==60
    groups={'all':rows,'large':[r for r in rows if r['motion_max_cm']>=5],'small':[r for r in rows if r['motion_max_cm']<5]}
    meas={k:metrics(v,tags)for k,v in groups.items()}
    print('total',len(rows))
    for k,m in meas.items():
        if m:
            print(k,m['measured'],m['common'],m.get('paired'),m.get('ci95'))
            for tag in tags:print(tag,*[round(m[tag][key],5)for key in ['dx','jaw','shape','texture','intensity']])
    if a.save:
        assert len(rows)==60
        dest=out/'matched_layers60.json'
        data=json.dumps(dict(groups=meas,rows=rows),indent=1,allow_nan=False)
        if dest.exists():assert data==dest.read_text()
        else:dest.write_text(data)

