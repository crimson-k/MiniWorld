"""Independent report of native-screen and synthetic-robust write policies on the same held-out training episodes."""
from pathlib import Path as P
import os,json,numpy as np,cv2
from rgb_io import rows,key
p=P(os.environ['mem']);c=P(os.environ['mc'])/'gate_descriptors'
cv2.setNumThreads(1)
config=json.load(open(p/'appearance_guard.json'))
q=cv2.ml.RTrees_load(str(p/'appearance_guard_quality.xml'))
j=cv2.ml.RTrees_load(str(p/'appearance_guard_texture.xml'))
out={}
for step in ['4000','3000']:
    features=[];scores=[];angles=[];base=[]
    for r in rows('dev'):
        with np.load(c/('dev_'+step+'_'+key(r)+'.npz'))as z:
            features.append(z['x']);scores.append(z['y']);angles.append(z['turn']);base.extend([len(base)]*len(z['x']))
    f=np.vstack(features);y=np.vstack(scores);turn=np.concatenate(angles)
    pred=q.predict(f)[1].ravel();extra=j.predict(f)[1].ravel()
    start=np.asarray(base)
    ix=start!=np.arange(len(y))
    q0=y[:,0];bad=ix&(q0<=.60);clear=ix&(q0>=.82);rare=turn&clear;vis=bad&(y[:,5]>=.60)&(y[:,7]>=128)
    sets=dict(poor=bad,malformed=vis,allclear=clear,clearturn=rare,occlusion=ix&((y[:,5]<.42)|(y[:,7]<128)))
    group={}
    for label,rank in [('genuine',pred),('mixed',pred*(.24+.76*np.clip(extra*1.25,0.,1.)))]:
        keep=(rank>=config['results'][label]['cut'])|~ix
        last=np.maximum.accumulate(np.where(keep,np.arange(len(q0)),0))
        ids=np.nonzero(ix)[0];chosen=last[ids-1]
        fallback=ids[bad[ids-1]]
        group[label]=dict(rejections={k:[int(np.sum(~keep&a)),int(a.sum())]for k,a in sets.items()},
             score_prev=float(q0[chosen].mean()),score_after_fault=float(q0[last[fallback-1]].mean()),
             good_after_fault=int((q0[last[fallback-1]]>=.82).sum()),denom_fault=len(fallback),
             good_fraction=float(np.mean(q0[chosen]>=.82)),held=int((~keep).sum()))
        assert config['results'][label]['dev'+step]['turned'][:2]==group[label]['rejections']['clearturn']
    print(step,group)
    out['dev'+step]=group
file=p/'screen_admission_stats.json'
if not file.exists():file.write_text(json.dumps(out,indent=2))
