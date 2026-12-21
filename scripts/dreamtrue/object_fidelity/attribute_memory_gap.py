"""Attribute the paired subject gap by first-view change, on the 8 training development clips."""
import sys,os,json,time
from pathlib import Path as P
from common import D,read_rows,key,nframes
from score_object_region import metrics,extract,torch,np,enc
import torch.nn.functional as F
area=P(os.environ['localdir'])
samples=json.loads((area/'development_inputs.json').read_text())
source={(x['task'],x['episode'],x['tag']):x for x in samples}
tags=sys.argv[1].split(',')
for label in tags:
 if len(label)>1 and label not in ('regional','recent'):
  for r in json.loads((area/'causal_transport'/label/'summary.json').read_text()):
   source[r['task'],r['episode'],label]=r
pool=sorted((r for r in read_rows('dev')if (r['task'],r['source_episode_index'],'GT')in source),key=nframes,reverse=True)
assert len(pool)==8
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
probe='--probe'in sys.argv
if probe:tags=tags[:1];pool=pool[:1]
model=enc.network(os.environ['dino_code'],P(os.environ['diroot'])/'model.safetensors')
tot={}
for r in pool:
 n=nframes(r);stem=key(r)
 with np.load(D/r['reward'])as a:
  pose=a['object_pose'][:n,0].astype('d')
  change=np.linalg.norm(pose[:,:3]-pose[0,:3],axis=-1)
  sim=np.clip(np.abs(pose[:,3:]@pose[0,3:]),0,1)
  rotated=np.degrees(2*np.arccos(sim))
 with np.load(area/'dev'/(stem+'.npz'))as a:
  c,v,t=a['crops'],a['valid'],F.normalize(torch.from_numpy(a['gt']).double(),dim=1)
 assert v.all()
 same=(change<.008)&(rotated<7.5)
 st=np.maximum.accumulate((~same)*1)==0
 print('sample',stem,int(st.sum()),int((~st).sum()),flush=True)
 for tag in tags:
  info=source[(r['task'],r['source_episode_index'],tag)]
  path=area/'causal_transport'/'analysis'/tag/(stem+'.npz')
  if path.exists():
   with np.load(path)as a:
    assert str(a['sha256'])==info['sha256']
    y=torch.from_numpy(a['ft'])
  else:
   y,h=extract(model,info,c,v)
   if not probe:
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb')as f:np.savez(f,sha256=h,ft=y.numpy())
  y=F.normalize(y.double(),dim=1)
  score=(y*t).sum(1).numpy()
  adj=(y[:-1]*y[1:]).sum(1).numpy()
  for k,m in [('before',st),('after',~st)]:
   tot.setdefault(tag+'_'+k,[]).append([m.mean(),(score*m).mean(),((1-score)*m).mean()/2,((1-adj)*m[1:]).mean()/2])
print('summary columns: fraction, same frame, contribution from mismatch, contribution from adjacent')
for tag,vals in tot.items():
 a,b,c,d=np.mean(vals,axis=0)
 print(tag,*np.array([a,b/max(a,1e-9),c,d]).round(6),flush=True)

