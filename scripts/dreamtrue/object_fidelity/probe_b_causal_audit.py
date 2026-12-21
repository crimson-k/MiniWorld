"""Offline audit only. Never import this module during model training or generation.
Score estimated 3-D motion against pose observations only after video completion.
Keep the B-probe calibration criteria. Aggregate per trajectory, not per frame.
"""
import argparse, hashlib, json, os
import numpy as np
from pathlib import Path
from probe_b_targets import gt,norm,sets,key,J,D,E
from common import K
from rgb_io import pred,O,sha
def paired(r,obs,vpath):
    file=J/'observed'/(key(r)+'.npz')
    with np.load(file) as q:
        g=q['reference'][::4]
    with np.load(obs/(key(r)+'.npz')) as f:
        assert str(f['source_sha'])==sha(pred(vpath,r))
        b=f['video'][::4]
    assert np.isfinite(b).all()
    y,orig,ok,_=gt(r)
    assert len(y)==len(g)-1==len(b)-1
    b=b[1:]-b[:1];g=g[1:]-g[:1]
    z=y[:,:3]
    full=np.ones(len(z),dtype=bool)
    good=ok&(norm(g-z)<.025)
    def uv(p):
        a=p+orig
        return K[0,0]*a[:,:2]/a[:,2:3].clip(min=.05)
    dp=norm(uv(b)-uv(z))
    e=norm(z-b);bg=norm(b-g)
    # The original screening rule. Demand two neighbouring valid groups.
    bad=good&(dp>20)&(e>.045)
    bad=bad&(np.r_[False,bad[:-1]]|np.r_[bad[1:],False])
    quality=norm(g-z)
    miss=norm(z)-norm(b)
    travel=norm(z)>.045
    motion=norm(b)>.045
    wrong_sign=good&travel&motion&((z*b).sum(-1)<0)
    support=np.zeros(len(z),bool)
    with np.load(D/r['reward']) as label:
        assert np.allclose(label['K'],K,atol=.002)
        support=label['table_support'][4:4+len(z)*4:4,0].astype(bool)
        contact=label['gripper_contact_count'][4:4+len(z)*4:4,0].sum(-1)>0
    up=(b-z)@E[:,2]
    pinned=good&support&(~contact)
    lift=pinned&(up>.045)
    def mean(x,mask):return float(np.mean(x[mask])) if mask.any() else None
    def feat(mask):return int(mask.sum())
    def ratio(mask,den):return mean(mask.astype(float),den)
    # Peak example is for manual checking, never inserted into the generator.
    idx=int(np.argmax(bad*e)) if bad.any() else 0
    return dict(key=key(r),id=r['episode_index'],task=r['task'],kind=r['trajectory_kind'],
            groups=len(z),visible=feat(ok),used=feat(good),bad=feat(bad),bad_fraction=ratio(bad,good),
            movement=feat(good&travel),opposite=feat(wrong_sign),supported=feat(pinned),possible_lift=feat(lift),
            error_cm=mean(e*100,good),error_cm_visible=mean(e*100,ok),error_cm_full=mean(e*100,full),
            error_cm_vs_gt_read=mean(bg*100,good),reference_cm=mean(quality*100,ok),
            error_px=mean(dp,good),miss_cm=mean(100*miss,good&travel),
            peak=dict(frame0=(idx+1)*4,video_cm=(b[idx]*100).round(2).tolist(),gt_cm=(z[idx]*100).round(2).tolist(),
                      delta_px=float(dp[idx]),delta_cm=float(100*e[idx])) if bad.any() else None)
def summary(rows):
    a=dict(videos=len(rows),flagged=sum(r['bad']>0 for r in rows),opposite=sum(r['opposite']>0 for r in rows),
           lifted=sum(r['possible_lift']>0 for r in rows))
    for name in 'visible used groups bad movement supported possible_lift'.split():
        a[name]=sum(r[name] for r in rows)
    for name in 'error_cm error_cm_visible error_cm_full error_cm_vs_gt_read reference_cm error_px miss_cm bad_fraction'.split():
        v=[r[name] for r in rows if r[name] is not None]
        a[name]=float(np.mean(v)) if v else None
    return a
def run(d):
    values=[paired(r,d.observe,d.video) for r in sets['test']]
    result=dict(source=str(d.video),observations=str(d.observe),rows=values,
        summary={q:summary([r for r in values if q=='all' or r['kind']==q or r['task']==q]) 
        for q in sorted(set(['all']+[r[k] for r in values for k in ('kind','task')]))})
    text=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)
    if d.output:
        dest=Path(d.output);dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():assert dest.read_text()==text
        else:dest.write_text(text)
    for k,v in result['summary'].items():
        print(k,v['videos'],v['flagged'],v['opposite'],v['lifted'],v['bad'],v['used'],v['groups'],*[round(v[a],3)for a in ('reference_cm','error_cm','error_cm_vs_gt_read','error_px','bad_fraction')])
def degrees(a,b):
    dot=np.einsum('nij,nij->n',a,b)
    return np.degrees(np.arccos(np.clip((dot-1)*.5,-1,1)))
def angles(o):
    results=[]
    for r in sets['test']:
        file=J/'observed'/(key(r)+'.npz')
        with np.load(file) as g,np.load(o.observe/(key(r)+'.npz')) as v:
            assert str(v['source_sha'])==sha(pred(o.video,r))
            A=g['refrot'][4::4]
            B=v['rot'][4::4]
        y,orig,valid,true=gt(r)
        assert len(A)==len(B)==len(true)
        r1=degrees(A,true)
        r2=degrees(B,true)
        r3=degrees(A,B)
        # Report all visible rotations and their separate GT-image calibration.
        # A symmetric object need not have observable rotation about its axis.
        if not valid.any():continue
        results.append((r['task'],r['episode_index'],r['trajectory_kind'],
             *[round(float(np.mean(x[valid])),3) for x in [r1,r2,r3]],
             float(np.nanmax(r2[valid])),float(np.nanmax(r1[valid]))))
    for name in ['all','clean','perturbed']+sorted(set(a[0] for a in results)):
        data=np.array([a[3:]for a in results if name in ('all',a[0],a[2])])
        print(name,len(data),data.mean(0)[:3].round(3).tolist())
    for a in results:
        if a[1] in [920094,920096,920190,920196]:
            print(a[1],np.round(a[3:],2).tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--observe',type=Path,default=J/'observed')
    p.add_argument('--video',type=Path,default=O/'4000step'/'B'/'inference')
    p.add_argument('--output',type=Path)
    p.add_argument('--rotation',action='store_true')
    opts=p.parse_args()
    if opts.rotation:angles(opts)
    else:run(opts)
