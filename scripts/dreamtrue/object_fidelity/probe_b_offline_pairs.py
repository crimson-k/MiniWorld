"""Offline fixed-pose readout of a completed rollout. No model or conditioning writes."""
from probe_b_observe import *
import argparse
def export():
    ap=argparse.ArgumentParser()
    ap.add_argument('inference',type=Path)
    ap.add_argument('poses',type=Path)
    ap.add_argument('--probe',action='store_true')
    o=ap.parse_args()
    assert o.inference.is_dir()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    loc=reader()
    w=torch.load(root/'visible_7200.pt',map_location='cpu',weights_only=False)
    assert not w['uses_arm'] and set(w['keys'])==set(map(key,rows('fit')))
    del w
    model=load_model('visible_7200')
    pool=sorted(rows('test'),key=length,reverse=True)
    assert len(pool)==120
    if o.probe:pool=pool[:1]
    o.poses.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    for i,r in enumerate(pool):
        path=o.poses/(key(r)+'.npz')
        video=pred(o.inference,r); digest=sha(video)
        if path.exists():
            with np.load(path) as z:
                assert digest==str(z['source_sha']) and z['video'].shape==(length(r),3)
            continue
        xyz,rot,_,_=observe(r,loc,model,video)
        assert xyz.shape==(length(r),3) and rot.shape==(length(r),3,3)
        assert np.isfinite(xyz).all()and np.isfinite(rot).all()
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,video=xyz,rot=rot,source_sha=digest)
        tmp.replace(path)
        if i%10==0:print(i,key(r),xyz.shape,round(time.monotonic()-started,1),torch.cuda.max_memory_reserved()//1048576)
    print('verified',len(pool),round(time.monotonic()-started,2))
if __name__=='__main__':export()
