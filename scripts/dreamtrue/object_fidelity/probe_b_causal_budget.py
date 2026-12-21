"""Offline error size versus achieved image motion. B± were generated without GT.
Never chooses a sign for inference. Image shifts measured independently by flow.
"""
from probe_b_targets import *
from probe_b_causal_layers import safe, out
import argparse
def episode(r,all_done):
    b,g,z,good,ok,cand,d,*_=cal(r)
    _,origin,_,_=gt(r)
    def proj(x):
        p=x+origin
        return 358.64218*p[:,:2]/p[:,2:]
    ij=np.arange(len(b))*4+4
    with np.load(out/'base'/(key(r)+'.npz'))as ff:
        p=ff['p']
    bp=p[ij]-p[0]
    miss=proj(z)-proj(bp)
    measured=proj(g)-proj(z)
    diff=proj(b)-proj(bp)
    n=len(p)
    valid=np.ones(len(ij),dtype=bool)
    changes={}
    for tag in ['xh18','live24']+(['xh18r']if all_done else []):
        v=[]
        for sign in 'pn':
            s=json.loads((out/(tag+sign)/(key(r)+'.json')).read_text())
            a=np.asarray(s['area0'])[ij];m=np.asarray(s['area'])[ij]
            vxy=np.array([s['tracks'][i][0][:2]if s['tracks'][i][0]is not None else [None,None]for i in ij],float)
            valid&=(a>60)&(m>60)&(m>a*.5)&(m<a*2)&np.isfinite(vxy).all(1)
            v.append(vxy)
        changes[tag]=np.stack(v)
    view=(ij>=.4*n)
    xlarge=abs(miss[:,0])>=15
    rows=dict(id=r['episode_index'],task=r['task'],total=len(b),screen=int(cand.sum()),active=int((cand&view).sum()),confirmed=int((cand&view&valid).sum()))
    for scope,sel in [('severe',cand&view),('xmajor',cand&view&xlarge),('all',good&view),('late',cand&(ij>=n*.65))]:
        q=sel&valid
        res=dict(total=int(sel.sum()),count=int(q.sum()))
        rows[scope]=res
        if not q.any():continue
        res.update(first=int(ij[q][0]),last=int(ij[q][-1]),error=safe(norm(miss[q])),xerror=safe(abs(miss[q,0])),yerror=safe(abs(miss[q,1])),
                   gt_readout_error=safe(norm(measured[q])),codec_discrepancy=safe(norm(diff[q])))
        for tag,m in changes.items():
            length=norm(m[:,q])
            # The gain in distance to target cannot exceed length, by triangle inequality.
            budget=length.max(0)
            res[tag]=dict(pixel_bound=safe(budget),dx=safe(m[0,q,0]-m[1,q,0]),recoverable=int((budget>=norm(miss[q])).sum()),maxx=safe(np.abs(m[:,q,0]).max(0)))
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--early',action='store_true');ap.add_argument('--save',action='store_true')
    a=ap.parse_args();assert not (a.early and a.save)
    rows=[episode(r,not a.early)for r in sets['test'] if r['trajectory_kind']=='perturbed']
    assert len(rows)==60
    groups={}
    print('trajectories with candidates / same during active / trackable',*[sum(v[k]>0 for v in rows)for k in ('screen','active','confirmed')])
    for scope in ('all','severe','xmajor','late'):
        valid=[r[scope]for r in rows if r[scope]['count']]
        if not valid:continue
        n=sum(v[scope]['total']for v in rows)
        stats=dict(clips=len(valid),count=sum(x['count']for x in valid),total=n)
        stats.update({k:safe([x[k]for x in valid])for k in ('error','xerror','yerror','gt_readout_error','codec_discrepancy')})
        for tag in ['xh18','live24']+(['xh18r']if not a.early else []):
            stats[tag]={k:safe([x[tag][k]for x in valid])for k in ('pixel_bound','dx','maxx')}
            stats[tag]['recoverable']=sum(x[tag]['recoverable']for x in valid)
        groups[scope]=stats
        print(scope,stats['clips'],stats['count'],stats['total'],np.round([stats[k]for k in ('error','xerror','yerror','gt_readout_error','codec_discrepancy')],3),
            [(tag,round(stats[tag]['pixel_bound'],3),round(stats[tag]['dx'],3),stats[tag]['recoverable'])for tag in ('xh18','live24','xh18r')if tag in stats])
    for r in rows:
        if r['confirmed']:
            m=r['severe'];print(r['id'],r['confirmed'],np.round([m['error'],m['xerror'],m['xh18']['pixel_bound'],m['xh18']['dx']],2))
    if a.save:
        p=out/'b4000_steering_budget.json'
        u=json.dumps(dict(rows=rows,groups=groups),indent=1,allow_nan=False)
        if p.exists():assert p.read_text()==u
        else:p.write_text(u)
