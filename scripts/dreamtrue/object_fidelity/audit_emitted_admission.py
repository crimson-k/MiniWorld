"""Offline quantification of memory writes on development C forecasts only. Never used as sampler input."""
from pathlib import Path as P
import json,os,numpy as np,sys
p=P(os.environ['mem']);c=P(os.environ['mc'])
def analysis(part):
 z=np.load(p/('emitted_guard_'+part+'.npz'))
 a=[np.load(c/'emitted_supervision'/(part[:-4]+'_'+part[-4:]+'_'+f+'.npz'))for f in z['files']]
 y=np.vstack([f['labels']for f in a]);x=z['scores']; ix=z['start']!=np.arange(len(y))
 v=np.vstack([f['view']for f in a]);turn=(v*v[z['start']]).sum(-1)<np.cos(np.deg2rad(20))
 q=y[:,0];bad=ix&(q<=.60);clear=ix&(q>=.82);rare=turn&clear;vis=bad&(y[:,5]>=.60)&(y[:,7]>=128)
 sets=dict(poor=bad,malformed=vis,allclear=clear,clearturn=rare,occlusion=ix&((y[:,5]<.42)|(y[:,7]<128)))
 result={}
 for label,admit in {
 'all':np.full(len(q),True),'unfiltered':x[:,0]>.9261037111282349,
 'admit':(x[:,0]>.89)|((x[:,4]>.37)&(x[:,6]>.60)&(x[:,12]>.64)),
 }.items():
   keep=admit|~ix
   last=np.maximum.accumulate(np.where(keep,np.arange(len(q)),0))
   ids=np.nonzero(ix)[0];chosen=last[ids-1]
   fallback=ids[bad[ids-1]]
   result[label]=dict(rejections={k:[int(np.sum(~keep&a)),int(a.sum())]for k,a in sets.items()},
        score_prev=float(q[chosen].mean()),score_after_fault=float(q[last[fallback-1]].mean()),
        good_after_fault=int((q[last[fallback-1]]>=.82).sum()),denom_fault=len(fallback),
        good_fraction=float(np.mean(q[chosen]>=.82)),held=int((~keep).sum()))
 return result
if __name__=='__main__':
 vals={k:analysis(k)for k in ('dev4000','dev3000')}
 dest=p/'emitted_admission_stats.json'
 if not dest.is_file():dest.write_text(json.dumps(vals,indent=2))
 print(vals['dev4000'])
