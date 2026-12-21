"""All-frame training pairs, separated before loading any labels.
Both motion forecasts are made by held-out-fold predictors on the fitting partition.
The t=0 observation, commanded FK and a MiniWorld render are the only image inputs.
"""
from sample_actor_view import *
from particle_observations import seed_mask
from hand_response import commands,tracked
from prepare_surface_labels import train_examples,root as cache,nframes,native
from motion_partitions import split
from common import video_write
from tempfile import TemporaryDirectory
from pathlib import Path
import time,sys
from concurrent.futures import ThreadPoolExecutor
def source(r):
    fname=key(r)+'.npz'
    p=native/fname
    if not p.exists():
        p=cache/'generator_states'/fname
        assert p.with_suffix('.json').is_file()
    with np.load(p)as u:
        x=u['bgr']
        assert len(x)==length(r) and u['task']==r['task'] and u['episode']==r['source_episode_index']
    with np.load(cache/'motion_fit'/fname)as a,np.load(cache/'servo_fit'/fname)as b:
        assert int(a['fold'])==int(b['fold'])==split(r)
        pose=a['pose']
        signal,frames=commands(r)
        motors=tracked(frames,signal[:,:,6],b['residual'])
    with np.load(cache/'observation_fit'/fname)as a,np.load(cache/'patch_fit'/fname)as b:
        top=a['first'];ref=b['ref']
    start=read_video(D/r['video'],[0])
    assert len(x)==len(pose)==len(motors[0])
    return x,top,ref,start,pose,motors
@torch.inference_mode()
def capture(nets,pack):
    raw,top,ref,im,pose,motors=pack
    base,draw,draw_f=nets
    field=draw_f(motors,slice(None));command=draw(motors,slice(None))
    ctx=torch.from_numpy(top)[None].cuda()
    tf=motors[0].reshape(-1,20,3,4)
    info=(batchval(im),seed_mask(batchval(ref),ctx),torch.tensor(pose,device='cuda'),torch.tensor(tf,device='cuda'),batchval(command),batchval(field))
    forecast=batchval(raw)
    previous=torch.cat([forecast[:1],forecast[:-1]])
    y,x,uv,q=observe(base,forecast,previous,info,ctx)
    assert torch.isfinite(y).all()
    return byte(y).cpu().numpy(),x.cpu().numpy(),uv.cpu().numpy(),q.cpu().numpy(),tf
def save(r,frame,x,flow,origin,tf,src,dest):
    # Only the predicted crop selects the training region. The loss code addresses labels separately.
    raw,top,ref,im,pose,motors=src
    q=np.arange(128)
    ii=(np.arange(len(x))[:,None,None],origin[:,1,None,None]+q[None,:,None],origin[:,0,None,None]+q[None,None,:])
    target=read_video(D/r['video'],range(len(x)))[ii]
    with np.load(cache/'fit'/(key(r)+'.npz'))as f:
        mask=f['masks'][np.arange(len(x[::4]))[:,None,None],ii[1][::4],ii[2][::4]]
        assert np.array_equal(f['gt'][np.arange(len(x[::4]))[:,None,None],ii[1][::4],ii[2][::4]],target[::4])
    with TemporaryDirectory(dir=dest)as folder:
        f=Path(folder)/'roundtrip.mp4'
        video_write(f,frame)
        observed=read_video(f,range(len(x)))[ii]
    assert np.array_equal(x[...,:3],frame[ii])
    with (dest/(key(r)+'.npz')).open('xb')as f:
        np.savez(f,images=x,origin=origin,flow=flow,first=ref,top=top,pose=pose,tf=tf,
            target=target,masks=mask,observed=observed)
    return len(frame)
def run(rank,world,probe):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    nets=base_model(),ArmRenderer(),Fields()
    dest=cache/('surface_video_pilot'if probe else 'surface_video_fit')
    dest.mkdir(exist_ok=True)
    pool=sorted(train_examples(),key=nframes,reverse=True)[rank::world]
    if probe:pool=pool[:2]
    pool=[r for r in pool if not(dest/(key(r)+'.npz')).exists()]
    t=time.monotonic();count=0
    if not pool:return
    with ThreadPoolExecutor(2)as tp:
        pack=tp.submit(source,pool[0]);job=None
        for j,r in enumerate(pool):
            src=pack.result()
            if j+1<len(pool):pack=tp.submit(source,pool[j+1])
            sample=capture(nets,src)
            if job is not None:count+=job.result()
            job=tp.submit(save,r,*sample,src,dest)
            if j%10==0:print(j,len(pool),key(r),count,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
        count+=job.result()
    print('finished',len(pool),count,round(time.monotonic()-t,2))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)

