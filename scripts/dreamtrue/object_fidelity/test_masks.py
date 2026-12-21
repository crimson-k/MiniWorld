"""Independent evaluator only. Prepared from GT pose files, never used by the prediction code."""
from geom import *
from concurrent.futures import ProcessPoolExecutor
import time
folder=S/'test_metrics'
def create(r):
    ids=np.arange(0,nframes(r),4)
    _,depth,_=render_gt(r,ids,1)
    vis=visible(depth,fk(r)[::4,...,3])
    out=folder/(key(r)+'.npz')
    with out.with_suffix('.writing').open('wb') as fp:
        np.savez_compressed(fp,vis=(vis.astype(np.uint8)*255),full=((depth>0).astype(np.uint8)*255))
    out.with_suffix('.writing').replace(out)
    return key(r),int((vis.sum((1,2))>=128).sum())
if __name__=='__main__':
    folder.mkdir(parents=True,exist_ok=True)
    rows=sorted([r for r in read_rows("test") if not (folder/(key(r)+'.npz')).is_file()],key=nframes,reverse=True)
    if sys.argv[1]=='probe':rows=rows[:8]
    t=time.time()
    with ProcessPoolExecutor(6) as pool:
        result=list(pool.map(create,rows))
    print('Evaluation masks',len(rows),'seconds',time.time()-t,'empty',[k for k,n in result if n<1])

