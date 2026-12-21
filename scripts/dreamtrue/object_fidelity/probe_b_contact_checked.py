"""Deployment and independent first-contact scoring use separate entry points.
At inference the only variable inputs are frame 0 geometry and commanded FK.
No robot state, future RGB, manifest annotations or object identities are read.
"""
from probe_b_contact_onset import Onset, describe
from probe_b_initial_depth import initial, levels, distances, finger_sets, home
from rgb_io import key,rows,D
import sys,os,time,torch,json,hashlib
from pathlib import Path
import numpy as np
root=home/'predicted_onsets'
def estimator():
    with np.load(home/'depth_probe'/'fit.npz')as z:
        model=dict(z)
        assert int(model['train_examples'])==432
    assert not {key(r)for r in rows('fit')}.intersection(key(r)for r in rows('test'))
    heads=[]
    for seed in [19,71,42]:
        m=torch.load(home/'depth_probe'/f'onset_{seed}.pt',map_location='cpu',weights_only=True)
        h=Onset(m['ch']);h.load_state_dict(m['weights'])
        assert m['fit_count']==432
        heads.append(h.eval().requires_grad_(False))
    return model,heads,finger_sets()[:,::2]
def estimate(row,model,heads,points):
    x=initial(row)
    d=distances(row,x,points)
    fea,closeness=describe(row,x,d,model)
    preds=torch.stack([h(torch.from_numpy(fea)).sigmoid()for h in heads]).mean(0).numpy()
    assert np.isfinite(preds).all() and len(preds)==row['raw_length']
    return {'proximity':closeness,'p':preds,'d':d}
def prepare(split,part=0,n=1,trial=False):
    mods=estimator()
    root.mkdir(exist_ok=True)
    data=rows(split)[part::n]
    if trial:data=[max(data,key=lambda r:r['raw_length'])]
    for row in data:
        path=root/(key(row)+'.npz')
        if path.exists():continue
        val=estimate(row,*mods)
        with path.open('xb')as f:np.savez_compressed(f,**val)
    print('ok',split,len(data),part,flush=True)
def report():
    # Offline scoring, after inference for the entire split is complete.
    files=rows('test');assert len(files)==120
    assert all((root/(key(r)+'.npz')).exists() for r in files)
    labels=list(map(json.loads,(D/'metadata_test.jsonl').read_text().splitlines()))
    table=[];pairs={}
    for r in labels:
        name=key(r)
        with np.load(root/(name+'.npz'))as z:
            p=z['p'];idx=int(p.argmax());q=float(p[idx]);pred=idx if q>=.5 else -1
            first=int((p>=.5).argmax()) if q>=.5 else -1
            a=z['proximity'];simple=int((a<.008).argmax()) if (a<.008).any()else -1
        with np.load(D/r['reward'])as f:
            touched=f['gripper_contact_count'][:,0].max(1)>0
            truth=int(touched.argmax()) if touched.any() else -1
            held=bool(f['gripper_holds'][:,0].any())
            moving=bool(np.linalg.norm(f['object_pose'][:,0,:3]-f['object_pose'][0,0,:3],axis=-1).max()>.05)
        assert len(p)==len(touched)
        rec=dict(task=r['task'],id=r['episode_index'],kind=r['trajectory_kind'],hit=truth,predict=pred,
             event=idx,threshold=first,nearest=simple,confidence=q,held=held,moving=moving)
        table.append(rec);pairs.setdefault(str(r['pair']),[]).append(rec)
    assert len(pairs)==60 and all(len(two)==2 for two in pairs.values())
    clash=[two for two in pairs.values()if sum(a['hit']>=0 for a in two)==1]
    def stats(lst,k):
        truth=np.array([r['hit']for r in lst]); pred=np.array([r[k]for r in lst])
        available=truth>=0;found=pred>=0;good=available&found
        err=np.abs(truth-pred)
        return dict(count=len(lst),positive=int(available.sum()),close2=int(((err<=2)&good).sum()),
            close4=int(((err<=4)&good).sum()),close8=int(((err<=8)&good).sum()),fn=int((available&~found).sum()),fp=int((found&~available).sum()),
            median=float(np.median(err[good]))if good.any()else None)
    def ok(r):return (r['hit']>=0)==(r['predict']>=0)
    main={}
    main['pair']={'count':len(clash),'both':sum(all(ok(r) for r in pair)for pair in clash),
                 'time':sum(all(ok(r)and abs(r['predict']-r['hit'])<=2 for r in pair)for pair in clash)}
    print(main['pair'])
    for group,ls in [('all',table),('perturbed',[z for z in table if z['kind']=='perturbed'])]+[(t,[z for z in table if z['task']==t])for t in sorted(set(a['task']for a in table))]:
        main[group]={k:stats(ls,k)for k in ('predict','threshold','nearest')}
        print(group,main[group]['predict'])
        if group=='all':print('alternative',main[group]['threshold'],main[group]['nearest'])
    v=json.dumps({'groups':main,'rows':table},allow_nan=False)
    path=home/'onsets_holdout.json'
    if path.exists():assert path.read_text()==v
    else:path.write_text(v)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='report':report()
    else:prepare(sys.argv[1],*map(int,sys.argv[2:4]),trial='--trial'in sys.argv)
