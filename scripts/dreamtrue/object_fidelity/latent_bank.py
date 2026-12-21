"""Build causal training latents from visible frames. No target metadata or asset lookups."""
import os,sys,json,time,torch,numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from rgb_io import D,O,X,rows,key,length,read_video,pred
from miniworld.vae.codec import vae_encode, load_wan22_vae
cache=Path(os.environ['mc'])
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    channel,rank,world,mode=sys.argv[1:5]
    parts=rows('fit')+rows('dev')
    assert len(parts)==480 and not(set(r['pair']for r in parts)&set(r['pair']for r in rows('test')))
    target=cache/channel
    target.mkdir(exist_ok=True)
    cfg=json.load(open(O/'4000step/C/launch.json'))['args']
    vae=load_wan22_vae(dict(vae_checkpoint=cfg[cfg.index('--vae_checkpoint')+1]))
    def src(r):return D/r['video'] if channel=='gt' else pred(X/'train_C4000',r)
    def read(r):
        assert r['split']=='train'
        frames=read_video(src(r),range(length(r)))
        return torch.from_numpy(frames[:,:,:,::-1].copy())
    subset=sorted([r for r in parts if src(r).is_file()],key=length,reverse=True)[int(rank)::int(world)]
    print('planned',len(subset),channel,rank,time.ctime())
    if mode=='probe':subset=subset[:2]
    subset=[r for r in subset if not (target/(key(r)+'.npy')).is_file()]
    t=time.time()
    with ThreadPoolExecutor(1) as workers:
        wait=None
        for i,r in enumerate(subset):
            rgb=read(r) if wait is None else wait.result()
            if i+1<len(subset):wait=workers.submit(read,subset[i+1])
            x=rgb.cuda().permute(3,0,1,2)[None].float().div_(127.5).sub_(1)
            with torch.autocast('cuda',torch.bfloat16):
                z=vae_encode(vae,x.contiguous())
            assert z.shape==(1,48,(length(r)+3)//4,15,20) and torch.isfinite(z).all(),z.shape
            v=z[0].transpose(0,1).contiguous().half().cpu().numpy()
            tmp=target/(key(r)+'.writing.npy')
            np.save(tmp,v,allow_pickle=False)
            tmp.replace(target/(key(r)+'.npy'))
            if i%20==0:print(i+1, v.shape,round(time.time()-t,2),round(torch.cuda.max_memory_allocated()/2**20))
    print('complete',time.ctime())
if __name__=='__main__':main()
