"""All perturbations, frozen same-pass intervention. Offline evaluation only.
No selection by measured response. One vote per track, uncertainty from a paired
stratified bootstrap over episodes, resampling within each of the six tasks.
"""
import numpy as np, json, argparse, os
from pathlib import Path
from probe_b_split import sets,key,D,K
from probe_b_causal_score import out,tmp
from probe_b_targets import gt,norm
from collections import Counter

def safe(a):
    x=np.asarray(a,dtype=np.float64)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None
def records(r,tags):
    k=key(r)
    zbase=out/'base'/(k+'.npz')
    with np.load(zbase)as file,np.load(K/(k+'.npz')) as original:
        assert str(file['code'])==str(original['latent_hash'])
        first=str(file['first'])
        n=int(file['n'])
    data={};mask={}
    for tag in tags:
        file=out/tag/(k+'.npz')
        with np.load(file) as z:
            assert str(z['first'])==first and int(z['n'])==n
            cfg=json.loads(str(z['settings']))
            assert cfg['split']=='test' and cfg['regressor']=='xyreg18' and cfg['axis']==2 and cfg['layer']==18 and not cfg['turn'] and not cfg['opposite_half']
            assert cfg['symmetric'] and cfg['odd'] and cfg['gain']==1
            assert cfg['lo']==1 and cfg['hi']==24 and cfg['start']==.4 and cfg['stop']==1
            assert cfg['sign']==(1 if tag.endswith('p')else -1)
            assert cfg['random']==tag.startswith('xh18r')
            assert cfg['predicted_support']=='xyloc18'
        v=json.loads(file.with_suffix('.json').read_text())
        a=np.asarray(v['area0']);b=np.asarray(v['area'])
        tr=np.array([[u if u is not None else [np.nan]*5 for u in t]for t in v['tracks']],float)
        vis=(a>60)&(b>60)&(b/(a.clip(1))<2)&(b/(a.clip(1))>.5)
        mask[tag]=vis&np.isfinite(tr[:,0,0])
        data[tag]=dict(x=tr[:,0,0],y=tr[:,0,1],arm=tr[:,1,2],jaw=tr[:,2,2],
                dx=np.array(v['mask_x'])[:,0]-np.array(v['mask0'])[:,0],
                rgb=np.array(v['photo'],float)[:,:3])
    valid=np.logical_and.reduce([mask[t]for t in tags])
    y,origin,vis,q=gt(r)
    ids=np.arange(n)
    def portion(t,a,b):
        take=(ids>=a*n)&(ids<b*n);both=take&valid
        row=dict(n=int(sum(take)),common=int(sum(both)),eligible=int(sum(take&np.isfinite(data[tags[0]]['x']))))
        if not both.any():return row
        def worst_arm(k,arms):
            q=[safe(d[k][take]) for d in arms]
            return max(q)if all(x is not None for x in q)else None
        for name in ['xh18','xh18r']:
            plus,minus=data[name+'p'],data[name+'n']
            dx=plus['x']-minus['x']
            l=np.flatnonzero(both)
            q=np.where(both,dx,np.nan)
            deltas=q[4:]-q[:-4]
            signs=dx[l]
            v=dict(right=safe(plus['x'][both]),left=safe(minus['x'][both]),
                contrast=safe(signs),median=float(np.median(signs)),vertical=safe(abs(plus['y'][both]-minus['y'][both])),
                center=safe((plus['dx']-minus['dx'])[both]),abs_per4=safe(abs(deltas)),
                arm=worst_arm('arm',(plus,minus)),
                jaw=worst_arm('jaw',(plus,minus)))
            def worst(k):
                d=json.loads((out/'reliability'/name/(key(r)+'.json')).read_text())
                g=[safe(np.array(d[j][k],float)[both])for j in 'pn']
                return min(g) if all(x is not None for x in g) else None
            v.update(iou=worst('shape'),texture=worst('sim'))
            row[name]=v
        row['paired']=row['xh18']['contrast']-row['xh18r']['contrast']
        row['specificity']=row['xh18']['contrast']-abs(row['xh18r']['contrast'])
        return row
    return dict(key=k,episode=r['episode_index'],task=r['task'],frames=n,motion_max_cm=100*float(norm(y[:,:3]).max()),
        pre=portion(0,0,.20),change=portion(1,.40,.65),end=portion(2,.65,1.),all=portion(3,.40,1.))

def summary(rows,interval=True):
    keep=[x for x in rows if x['end']['common']>0]
    first=[q for q in keep if q['pre']['common']>0]
    ans=dict(total=len(rows),measured=len(keep),pre_and_final=len(first),
        eligible=sum(r['end']['n']for r in rows),common=sum(r['end']['common'] for r in rows))
    if not keep:return ans
    for name in ['xh18','xh18r']:
        stats={k:safe([row['end'][name][k]for row in keep]) for k in keep[0]['end'][name].keys()}
        stats['over_1px']=sum(r['end'][name]['contrast']>1. for r in keep)
        stats['over_2px']=sum(r['end'][name]['contrast']>2. for r in keep)
        stats['positive']=sum(r['end'][name]['contrast']>0 for r in keep)
        stats['both_directions']=sum(r['end'][name]['left']<0<r['end'][name]['right'] for r in keep)
        stats['median_contrast']=float(np.median([r['end'][name]['contrast'] for r in keep]))
        stats['pre']=safe([r['pre'][name]['contrast']for r in first])
        stats['pre_to_final']=safe([r['end'][name]['contrast']-r['pre'][name]['contrast']for r in first])
        stats['peak_arm']=max((r['end'][name]['arm']for r in keep if r['end'][name]['arm'] is not None),default=None)
        stats['peak_jaw']=max((r['end'][name]['jaw']for r in keep if r['end'][name]['jaw'] is not None),default=None)
        ans[name]=stats
    ans['paired']=safe([r['end']['paired'] for r in keep])
    ans['wins_over_random_magnitude']=sum(r['end']['specificity']>0 for r in keep)
    if interval:
        rng=np.random.default_rng(42)
        group={}
        for r in keep:group.setdefault(r['task'],[]).append(r['end']['paired'])
        x=np.concatenate([rng.choice(v,(10000,len(v)),replace=True) for v in group.values()],1).mean(1)
        ans['paired_ci95']=np.quantile(x,[.025,.975]).tolist()
    return ans
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true')
    a=ap.parse_args()
    rows=[r for r in sets['test']if r['trajectory_kind']=='perturbed']
    assert len(rows)==60 and set(Counter(r['task']for r in rows).values())=={10}
    assert len({r['pair']for r in rows})==60
    tags=['xh18p','xh18n','xh18rp','xh18rn']
    if not a.run:
        print('Protocol',len(rows),tags);raise SystemExit
    r=[records(row,tags) for row in rows]
    result=dict(summary=summary(r),by_motion={'moving':summary([v for v in r if v['motion_max_cm']>=5]),'small':summary([v for v in r if v['motion_max_cm']<5])},by_task={t:summary([x for x in r if x['task']==t])for t in sorted(set(x['task']for x in r))},rows=r)
    v=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)
    dest=out/'xh18_perturbed60.json'
    if dest.exists():assert dest.read_text()==v
    else:dest.write_text(v)
    print(json.dumps(result['summary']))
    for name,d in result['by_motion'].items():
        print(name,d['measured'],d['xh18']['over_1px'],d['paired'],d['paired_ci95'])
    for t,z in result['by_task'].items():
        print(t,z['measured'],z['xh18']['both_directions'],z['xh18']['contrast'],z['xh18r']['contrast'],z['xh18']['jaw'])

