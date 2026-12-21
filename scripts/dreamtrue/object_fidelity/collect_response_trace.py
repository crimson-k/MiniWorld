"""Build strictly separated command / forecaster features and train-only movement targets.
One time step is one RGB frame. No true arm tracking or true object pose enters inputs().
"""
from clip_material_buffer import load
from prepare_surface_labels import train_examples,key,root,Rotation,E,D
from rgb_io import rows,length
from torch.nn import functional as F
from pathlib import Path
import numpy as np,torch,time,sys
def summarize(pictures):
    # Five current actor channels, raw C, forecast object warp, texture reliability,
    # current robot cover, predicted fingertip cover, view of the empty background.
    v=torch.cat([pictures[...,:8],pictures[...,16:20],pictures[...,11:12],pictures[...,15:16],pictures[...,21:24]],-1)
    return F.avg_pool2d(v.permute(0,3,1,2).float(),3,3,1,count_include_pad=False).round().byte().permute(0,2,3,1)
def input_view(pictures,pose,link,origin,first):
    # Rigid gripper and jaw component coordinates from the command-side servo predictor.
    tf=link[:,[6,7,8,16,17,18]]
    cam=torch.tensor(E.copy(),dtype=torch.float,device=tf.device)
    base=cam[None,None,:,:3]@tf
    base[:,:,:,3]+=cam[:,3]
    imgs=torch.cat([summarize(part)for part in pictures.split(48)])
    return imgs,pose,base,origin,first
def name(probe):
    return root/('sensor_trace_sample'if probe else 'sensor_trace_fit')
def run(probe):
    torch.set_num_threads(1)
    packet,_,keys=load(probe)
    x,uv,group,ref,origin,pose,top,tf,start,size=packet
    q=name(probe)
    q.mkdir(exist_ok=False)
    work={key(r):r for r in train_examples()}
    assert set(keys)<=set(work)and set(work)==set(map(key,rows('fit')))
    t=time.monotonic()
    b=0
    for i,k in enumerate(keys):
        r=work[k]
        n=length(r)
        assert n==size[i].item() and int(start[i])==b
        item=slice(b,b+n)
        data=input_view(x[item],pose[item],tf[item],origin[item],ref[i])
        # Nothing below here is a model input. These targets are exclusively for the loss.
        with np.load(D/r['reward'])as f:
            y=f['object_pose'][:n,0].astype('d')
            assert np.max(abs(E-f['E']))<1.e-5
        t0=Rotation.from_quat(y[:,[4,5,6,3]]).as_matrix()
        camrot=E[:,:3]@t0
        a=camrot@camrot[0].T
        p=y[:,:3]@E[:,:3].T+E[:,3]
        target=np.c_[p,a.reshape(n,9)].astype('f')
        np.savez(q/(k+'.npz'),**{name:z.cpu().numpy()for name,z in zip(('view','pose','tf','origin','first'),data)},target=target)
        b+=n
        if i%80==0:print('stored',i+1,b,round(time.monotonic()-t,3))
    print('saved',len(keys),b,time.monotonic()-t)
if __name__=='__main__':run('--probe'in sys.argv)

