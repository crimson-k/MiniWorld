"""Prepare geometry labels and RGB training examples, not available in the sampler."""
from geom import *
from concurrent.futures import ProcessPoolExecutor
import sys,time,resource,shutil
def build(r):
    n=nframes(r)
    dest=S/'gt'/(key(r)+'.npz')
    if dest.is_file():return
    idx=np.arange(0,n,4)
    gt=bgr(D/r['video'],idx);arm=fk(r)[idx,...,3].copy()
    rgb,depth,pose=render_gt(r,idx,1)
    vis=visible(depth,arm)
    with np.load(D/r['reward']) as h:
        px=h['object_pixels'][idx,0]
    area=vis.sum((1,2))
    features=np.stack([area,px],1)
    x=np.concatenate([gt,arm[...,None],rgb,(vis*255).astype(np.uint8)[...,None],(depth>0).astype(np.uint8)[...,None]*255],axis=-1)
    assert x.shape==(len(idx),240,320,9)
    tmp=dest.with_suffix('.writing')
    with tmp.open('wb') as f:np.savez(f,x=x,pose=pose,features=features)
    tmp.replace(dest)
    return int(np.max(abs(area-px))),int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    allrows=read_rows('fit')+read_rows('dev')
    (S/'gt').mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(S).free>30000000000
    rows=sorted([r for r in allrows if not (S/'gt'/(key(r)+'.npz')).exists()],key=lambda r:-r['raw_length'])
    if sys.argv[1]=='probe':rows=rows[:8]
    start=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        for i,val in enumerate(pool.map(build,rows)):
            if i%40==0 or i==len(rows)-1:print(i+1,len(rows),val,round(time.monotonic()-start,1),flush=True)

