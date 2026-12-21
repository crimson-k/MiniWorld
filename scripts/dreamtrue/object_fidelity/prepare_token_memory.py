"""Training-only geometric correspondence labels and VAE command render caches."""
import os,sys,time,json
import torch,numpy as np
from pathlib import Path
from rgb_io import rows,robot,key,length,O
from miniworld.vae.codec import load_wan22_vae,vae_encode
from miniworld.dreamtrue import encode_render
root=Path(os.environ['scene']).parent/'surface_train_20261216'
def train_index():
    fit=rows('fit')
    assert len(fit)==432 and not(set(r['pair']for r in fit)&set(r['pair']for r in rows('dev')+rows('test')))
    return fit

def targets(r):
    # Labels for the geometric auxiliary objective only. Each cell corresponds
    # to a patch at the observed RGB endpoint for the causal VAE representation.
    with np.load(root/'fit'/(key(r)+'.npz'))as f:
        uv=f['uv'];m=f['masks']
    n=len(m)
    def pool(a):
        return a.reshape(n,15,16,20,16,-1).mean(axis=(2,4),dtype='f')
    ok=uv[...,2:3].astype('f')
    frac=pool(ok)
    xy=pool(uv[...,:2].astype('f')*ok/32.)/frac.clip(1e-6)
    return np.concatenate([pool(m)/255.,frac,xy],axis=-1).astype(np.float16)
@torch.inference_mode()
def run(rank,shards,pilot):
    torch.set_num_threads(1)
    cfg=json.load(open(O/'4000step/C/launch.json'))['args']
    vae=load_wan22_vae(dict(vae_checkpoint=cfg[cfg.index('--vae_checkpoint')+1]))
    todo=sorted(train_index(),key=length,reverse=True)[rank::shards]
    folder=root/'token_fit'
    folder.mkdir(exist_ok=True)
    t=time.monotonic()
    for j,r in enumerate(todo):
        n=length(r)
        path=folder/(key(r)+'.npz')
        if path.exists():continue
        data=robot(r,range(n))
        with torch.autocast('cuda',torch.bfloat16):
            z,mask=encode_render(vae,torch.from_numpy(data).cuda()[None],8)
        assert z.shape==(1,96,(n+3)//4,15,20)and torch.isfinite(z).all()
        x=z[0].transpose(0,1).contiguous().half().cpu().numpy()
        m=np.packbits(data[...,3]!=0,axis=-1)
        y=targets(r)
        assert y.shape==(len(x),15,20,5)
        if pilot:
            # Re-evaluate the first 125-frame window to check causal alignment.
            with torch.autocast('cuda',torch.bfloat16):
                win,_=encode_render(vae,torch.from_numpy(data[:125]).cuda()[None],8)
            err=(win-z[:,:,:32]).abs()
            print('causal first window',err.max().item(),err.mean().item())
        with path.open('xb')as f:np.savez(f,arm=x,packed_mask=m,supervision=y)
        if j%12==0 or pilot:print('write',j+1,key(r),n,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
        if pilot:break
    print('completed',rank,round(time.monotonic()-t,2))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)

