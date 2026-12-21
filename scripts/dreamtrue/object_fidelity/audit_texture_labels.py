from common import *
import sys
from collections import defaultdict
root=S.parent/'surface_train_20261216'
tasks=defaultdict(list)
for i,r in enumerate(sorted(read_rows('fit'),key=nframes,reverse=True)[:(1 if '--probe'in sys.argv else 432)]):
    k=key(r)
    with np.load(root/'fit'/(k+'.npz'))as f:
        vis=f['masks'][...,0]>0
        uv=f['uv'];valid=uv[...,2]>0
        counts=vis.sum((1,2));seen=valid.sum((1,2))
    with np.load(S/'gt'/(k+'.npz'))as f:
        pose=f['pose']
        dist=np.linalg.norm(pose[:,:3]-pose[0,:3],axis=1)
    w=dist>.015
    tasks[r['task']].append([counts[~w].sum(),seen[~w].sum(),counts[w].sum(),seen[w].sum(),seen.sum()>0,seen[w].sum()>0,w.any(),int(counts.sum())])
for q,t in tasks.items():
    a,b,c,d,g,h,u,o=np.array(t).sum(0)
    print(q,len(t),'initial UV',round(b/max(a,1),3),'moved UV',round(d/max(c,1),3),g,h,u,o)
