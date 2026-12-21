"""Verify pre-encode C input identity with the released C rollouts. No metric access."""
from rgb_io import O,rows,key,pred,sha,read_video,length
from common import S,video_write
from pathlib import Path
import json,time,sys,os,numpy as np,tempfile
from concurrent.futures import ThreadPoolExecutor
p=Path(os.environ['runroot'])
def verify(arg):
    step,r=arg
    n=length(r)
    root=O/(step+'step')/'C'
    model=json.loads((root/'summary.json').read_text())['checkpoint']
    raw=S/('guideFinal'+step)/'raw'/(key(r)+'.npz')
    official=pred(root/'inference',r)
    with np.load(raw)as z:
        assert str(z['step'])==model and z['episode']==r['source_episode_index'] and str(z['task'])==r['task']
        v=z['bgr']
        assert v.shape==(n,240,320,3)and v.dtype==np.uint8
    sh=sha(official)
    with tempfile.TemporaryDirectory(dir=p)as temp:
        file=Path(temp)/'verify.mp4'
        video_write(file,v)
        matched=sha(file)==sh
        if not matched:assert np.array_equal(read_video(file,range(n)),read_video(official,range(n)))
    return dict(step=step,key=key(r),frames=n,raw=str(raw),raw_sha256=sha(raw),reference_sha256=sh,binary_match=matched)
def check(probe):
    allrows=sorted(rows('test'),key=length,reverse=True)
    assert len(allrows)==120
    todo=[(s,r)for r in allrows for s in ['3000','4000']]
    if probe:todo=todo[:3]
    dt=time.monotonic();results=[]
    with ThreadPoolExecutor(3)as pool:
        for info in pool.map(verify,todo):
            results.append(info)
            if len(results)%30==0:print(len(results),round(time.monotonic()-dt,1))
    if not probe:
        with (p/'C_prediction_provenance.json').open('x')as fp:json.dump(results,fp,indent=2)
    print('verified',len(results),'binary matches',sum(int(r['binary_match'])for r in results),'time',round(time.monotonic()-dt,1))
if __name__=='__main__':check('--probe'in sys.argv)

