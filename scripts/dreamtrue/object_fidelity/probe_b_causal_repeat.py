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
def one(r,seed):
    tagname='live24' if seed==42 else 'se'+str(seed)
    tags=[tagname+ch for ch in ('p','n','rp','rn')]
    base='base' if seed==42 else 'base'+str(seed)
    k=key(r)
    zbase=out/base/(k+'.npz')
    with np.load(zbase)as file,np.load(K/(k+'.npz')) as original:
        assert (str(file['code'])==str(original['latent_hash']))==(seed==42)
        if seed!=42:assert int(file['seed'])==seed 
        with np.load(out/'base'/(k+'.npz'))as fixed:assert str(fixed['first'])==str(file['first'])
        first=str(file['first'])
        n=int(file['n'])
    data={};mask={}
    for tag in tags:
        file=out/tag/(k+'.npz')
        with np.load(file) as z:
            assert str(z['first'])==first and int(z['n'])==n
            cfg=json.loads(str(z['settings']))
            assert int(cfg.get('seed',42))==seed
            assert cfg['split']=='test' and cfg['regressor']=='r24state'
            assert cfg['symmetric'] and cfg['odd'] and cfg['gain']==1
            assert cfg['lo']==1 and cfg['hi']==24 and cfg['start']==.4 and cfg['stop']==1
            assert cfg['sign']==(1 if tag.endswith('p')else -1)
            assert cfg['random']==tag.startswith(tagname+'r')
            assert cfg['predicted_support']=='sr24'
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
        for name in [tagname,tagname+'r']:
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
            row['live24'+('r' if name.endswith('r')else '')]=v
        row['paired']=row['live24']['contrast']-row['live24r']['contrast']
        row['specificity']=row['live24']['contrast']-abs(row['live24r']['contrast'])
        return row
    return dict(seed=seed,key=k,episode=r['episode_index'],task=r['task'],frames=n,motion_max_cm=100*float(norm(y[:,:3]).max()),
        pre=portion(0,0,.20),change=portion(1,.40,.65),end=portion(2,.65,1.),all=portion(3,.40,1.))


from probe_b_causal_all60 import summary
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,nargs='+',default=[42,43,44]);a.add_argument('--save',action='store_true')
    x=a.parse_args()
    tracks=set(map(int,'920192 920242 920041 920143 920090 920294 920096 920190 920196'.split()))
    six=set(map(int,'920192 920242 920041 920143 920090 920294'.split()))
    pool=[r for r in sets['test'] if r['episode_index']in tracks]
    assert len(pool)==9 and len(six)==6
    stats=[]
    for seed in x.seed:
        a=[one(r,seed) for r in pool]
        stats.extend(a)
        for tag,rows in [('preselected',[r for r in a if r['episode']in six]),('other',[r for r in a if r['episode']not in six])]:
            s=summary(rows,False)
            print(seed,tag,s['measured'],round(s['live24']['contrast'],4),round(s['live24r']['contrast'],4),s['live24']['over_1px'],round(s['live24']['jaw'],4))
    for r in sorted(tracks):
        effects=[v['end'].get('paired')for v in stats if v['episode']==r]
        print(r,'*' if r in six else '-',np.array(effects,float).round(3))
    if x.save:
        assert x.seed==[42,43,44]
        f=out/'live24_noise_repetition.json'
        result={'selected':sorted(six),'rows':stats}
        s=json.dumps(result,allow_nan=False)
        if f.exists():assert f.read_text()==s
        else:f.write_text(s)

