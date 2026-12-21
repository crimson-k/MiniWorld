"""Causal motion tests. Baseline uses unchanged B and the original serial RNG order.
No annotations or videos after frame 0 enter the generator. Only its own generated
RGB and the action render are used for localizing the visible interaction.
"""
from probe_b_motion import *
import probe_b_motion as b
from common import video_write
from surface_patches import batchval,reader
from rgb_io import read_video,robot,length
from probe_b_steer_observe import observe,load_model
import contextlib
from torch.nn import functional as F
OUT=Path(os.environ['cause'])
TMP=Path(os.environ['cwork'])
@torch.no_grad()
def readout(row, raw):
    with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',enabled=False):
        if not hasattr(readout,'loc'):
            readout.loc=reader()
            readout.model=load_model('visible_7200')
        return observe(row,readout.loc,readout.model,raw)
def to_bgr(rgb):
    return (((rgb[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).to(torch.uint8)).cpu().numpy()[...,::-1].copy()
def save(r,name,y,rgb,**extra):
    k=key(r)
    stem=OUT/name/k
    temp=TMP/name/k
    stem.parent.mkdir(parents=True,exist_ok=True)
    temp.parent.mkdir(parents=True,exist_ok=True)
    code=sha(y.half().contiguous().cpu().numpy().tobytes())
    if name=='base':
        with np.load(K/(k+'.npz')) as f:
            if 'latent_hash' in f:assert code==str(f['latent_hash']),k
    im=to_bgr(rgb)
    assert len(im)==length(r)
    if name!='base':
        assert np.array_equal(im[0],np.load(TMP/'base'/(k+'.npy'),mmap_mode='r')[0])
    np.save(temp.with_suffix('.npy'),im)
    p,m=readout(r,temp.with_suffix('.npy'))
    assert p.shape==(len(im),3) and m.shape==(len(im),2,240,320)
    movie=stem.with_suffix('.mp4')
    if not movie.exists():video_write(movie,im,14)
    meta=dict(p=p,m=m,code=code,key=k,n=len(im),first=sha(im[0].tobytes()),**extra)
    with stem.with_suffix('.writing').open('wb') as fp:
        np.savez_compressed(fp,**meta)
    stem.with_suffix('.writing').replace(stem.with_suffix('.npz'))
    print("SAVED",name,k,code[:10],len(im),torch.cuda.max_memory_reserved()//1048576,flush=True)
class Baseline:
    def __init__(self,net):self.net=net
    def reset(self,n):pass
    def seal(self,r,y,rgb):
        save(r,'base',y,rgb)
        print("TIMER",key(r),round(time.monotonic()-self.start,2))
def selected(split,ids,name):
    pool=rows(split)
    requested=set(map(int,ids))
    files={r['episode_index']:key(r) for r in pool if r['episode_index'] in requested}
    assert files.keys()==requested and len(requested)>0
    return {k for k in files.values() if not (OUT/name/(k+'.npz')).exists()}
def replay(cls,name,split,ids):
    pick=selected(split,ids,name)
    if not pick:return
    b.Tap=cls
    b.J=OUT/name
    b.J.mkdir(exist_ok=True,parents=True)
    b.run(split,pick,True)
    assert not selected(split,ids,name)
if __name__=='__main__':
    replay(Baseline,'base',sys.argv[1],sys.argv[2:])
