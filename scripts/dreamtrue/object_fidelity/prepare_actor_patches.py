"""Crop the model outputs before scoring. Auxiliary targets are stored separately."""
from sample_actor_view import *
from particle_observations import seed_mask
from hand_response import commands,tracked
from prepare_surface_labels import train_examples,root as cache,nframes,native
from motion_partitions import split
import sys,numpy as np,time
from concurrent.futures import ThreadPoolExecutor
def gather(r):
    k=key(r)+'.npz'
    with np.load(cache/'fit'/k)as x,np.load(cache/'observation_fit'/k)as a,np.load(cache/'patch_fit'/k)as b:
        raw=x['images'][:,:,:,:6].copy()
        ref=b['ref']
        top=a['first']
        im=x['ref']
    with np.load(cache/'motion_fit'/k)as f,np.load(cache/'servo_fit'/k)as u:
        assert int(f['fold'])==int(u['fold'])==split(r)
        pose=f['pose'][::4]
        arms=u['rgba']
        signal,frames=commands(r)
        tf=tracked(frames,signal[:,:,6],u['residual'])[0][::4].reshape(-1,20,3,4)
    field=np.load(cache/'field_fit'/(key(r)+'.npy'))
    assert len(pose)==len(arms)==len(raw)==len(field)
    return r,raw,ref,top,im,pose,arms,tf,field
def process(net,z,d):
    r,raw,ref,top,im,pose,arms,tf,field=z
    a,b=batchval(raw).chunk(2,1)
    ctx=torch.from_numpy(top)[None].cuda()
    info=(batchval(im[None]),seed_mask(batchval(ref),ctx),torch.tensor(pose,device='cuda'),torch.tensor(tf,device='cuda'),batchval(arms),batchval(field))
    y,x,uv,q=observe(net,a,b,info,ctx)
    assert torch.isfinite(y).all()
    # Only now load the targets at predicted crop centers. GT never moves the input crop.
    ii=tuple(z.cpu().numpy() for z in addr(q))
    with np.load(cache/'fit'/(key(r)+'.npz'))as l:
        target=np.concatenate([l['gt'][ii],l['masks'][ii]],3)
    with np.load(cache/'stereo_fit'/(key(r)+'.npz'))as fid:
        xy=fid['uv'][ii]
    with (d/(key(r)+'.npz')).open('xb')as f:
        np.savez(f,images=x.cpu().numpy(),origin=q.cpu().numpy(),target=target,uv=xy,flow=uv.cpu().numpy(),pose=pose,first=ref,top=top)
    return len(pose)
def main(mode,rank=0,total=1):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    net=base_model()
    d=cache/('capture_texel_trial'if mode else 'capture_texel_fit')
    d.mkdir(exist_ok=True)
    queue=sorted(train_examples(),key=nframes,reverse=True)[rank::total]
    if mode:queue=queue[:3]
    queue=[r for r in queue if not (d/(key(r)+'.npz')).exists()]
    start=time.monotonic();count=0
    with ThreadPoolExecutor(max_workers=2)as p:
        jobs=[p.submit(gather,r)for r in queue[:3]]
        for j in range(len(queue)):
            z=jobs.pop(0).result()
            if j+3<len(queue):jobs.append(p.submit(gather,queue[j+3]))
            count+=process(net,z,d)
            if j%30==0:print(j+1,len(queue),count,round(time.monotonic()-start,2))
    print('finished',len(queue),count,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':main('--probe'in sys.argv,int(sys.argv[1]),int(sys.argv[2]))

