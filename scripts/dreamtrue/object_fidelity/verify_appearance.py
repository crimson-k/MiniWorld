"""Replay the locked camera feed in small increments and compare with the published batched reader."""
from stream_appearance import VideoAppearance
import os,sys,time
from pathlib import Path
import numpy as np,torch
assert 'rgb_io'not in sys.modules and 'memory_crops'not in sys.modules
weights=Path(os.environ['mem'])
torch.set_num_threads(1)
reader=VideoAppearance(weights)
assert 'rgb_io'not in sys.modules and 'memory_crops'not in sys.modules
from read_motion import read,tensor
from copy_detail import retrieve
from fit_motion import native
from rgb_io import key,length,rows,robot,read_video,D

@torch.inference_mode()
def replay(row,s,mode):
    with np.load(native('test',s)/(key(row)+'.npz'))as inp:cur=inp['bgr']
    initial=read_video(D/row['video'],[0])
    n=len(cur);assert n==length(row)
    fk=robot(row,range(n))
    x,a,c=map(tensor,(cur,initial,fk))
    ref=read(reader.field,x,a,c,['all'])
    raw=retrieve(reader.detector,a,x,c,ref,['contour','atlas_focusink'],{'edge':reader.body})
    ref={'MR':ref['all'],'ML':raw['contour'],'M':raw['atlas_focusink']}
    expected={t:z.permute(0,2,3,1).mul(255).round().byte().cpu().numpy() for t,z in ref.items()}
    del ref,raw
    torch.cuda.synchronize(); start=time.monotonic()
    reader.begin(initial)
    # Frame zero then independent chunks of 8 frames, including a short terminal chunk.
    lengths=[(0,1)]+[(k,min(k+8,n))for k in range(1,n,8)]
    out=[]
    for lo,hi in lengths:
        out.append(reader.push(cur[lo:hi],fk[lo:hi],True))
    dt=round(time.monotonic()-start,3)
    assert reader.next==len(cur)
    for tag,x0 in expected.items():
        body=np.concatenate([q[tag]for q in out])
        d=np.abs(body.astype('int16')-x0)
        print(s,key(row),tag,n,dt,int(d.max()),int((d>0).sum()),round(d.mean(),9),flush=True)
        assert np.array_equal(body,x0)
    if mode=='probe':
        reader.begin(initial[0])
        seq=[reader.push(cur[:3],fk[:3]),reader.push(cur[3:12],fk[3:12]),reader.push(cur[12:32],fk[12:32])]
        assert np.array_equal(np.concatenate(seq),expected['M'][:32])
        print('unaligned chunk sizes 3,9,20 exact')
if __name__=='__main__':
    step,mode=sys.argv[1:3]
    candidates=rows('test')
    items=sorted(candidates,key=length,reverse=True)[:1] if mode=='probe' else [r for r in candidates if r['source_episode_index']in(920143,920297,920043,920099,920192,920245)]
    assert len(items)==(1 if mode=='probe'else 6)
    for row in items:replay(row,step,mode)
    print('peak',torch.cuda.max_memory_allocated()//2**20)
