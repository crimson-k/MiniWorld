"""Controlled export test. Frozen uncompressed frames from the exact C rerun.
Check re-encoding equality before computing any secondary codec comparison.
"""
from common import *
from concurrent.futures import ThreadPoolExecutor
import sys,hashlib,time
def export(r,step):
    with np.load(S/('guideFinal'+step)/'raw'/(key(r)+'.npz')) as data:
        assert str(data['task'])==r['task'] and int(data['episode'])==r['source_episode_index']
        v=data['bgr']
    assert v.shape==(nframes(r),240,320,3) and v.dtype==np.uint8
    base=O/(step+'step')/'C/inference';src=pred(base,r)
    for k,crf,offset in [('raw',None,0),('tone',None,1),('rate',12,0),('rate_tone',12,1)]:
        dst=pred(X/('codec'+step)/k,r)
        if dst.exists():continue
        src0=np.minimum(v.astype(np.uint16)+1,255).astype(np.uint8) if offset else v
        video_write(dst,src0,crf=crf)
        if k=='raw':
            same=hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest()
            if not same:assert np.array_equal(bgr(src,range(nframes(r))),bgr(dst,range(nframes(r))))
            dst.unlink()
def main(step,phase):
    dest=X/('codec'+step)
    dest.mkdir(exist_ok=True)
    (dest/'methods.json').write_text(json.dumps({s:dest.name+'/'+s for s in ['tone','rate','rate_tone']}))
    todo=sorted(read_rows('test'),key=nframes,reverse=True)
    if phase=='probe':todo=todo[:4]
    print(step,len(todo),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(lambda r:export(r,step),todo)):
            if i%20==19:print(i+1,len(todo),time.ctime(),flush=True)
if __name__=='__main__':main(*sys.argv[1:3])

