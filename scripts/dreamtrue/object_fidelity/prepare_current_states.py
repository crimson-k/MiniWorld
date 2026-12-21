"""Estimate first-view codes for the fitting clips, using model inputs only."""
from detect_photo_shape import VisualPrior
from prepare_surface_labels import train_examples,nframes,key,root as cache
from contact_physics import response_motion,commands
from motion_partitions import split
from concurrent.futures import ThreadPoolExecutor
import os,sys,time,numpy as np,torch
def get(item):
    name=key(item)+'.npz'
    with np.load(cache/'capture_texel_fit'/name)as f:
        ref=f['first'];top=f['top'];pose=f['pose']
    with np.load(cache/'servo_fit'/name)as a:
        assert int(a['fold'])==split(item)
        q,F=commands(item)
        arm=response_motion(q,F,a['residual'])[::4]
    return pose,ref,top,arm
@torch.inference_mode()
def run(tag,probe):
    torch.set_num_threads(1)
    all_rows=sorted(train_examples(),key=nframes,reverse=True)
    if probe:all_rows=all_rows[:4]
    model=VisualPrior(tag)
    dest=cache/("colour_orientation_"+tag+("_trial"if probe else ""))
    dest.mkdir(exist_ok=False)
    t=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        todo=[pool.submit(get,r)for r in all_rows[:3]]
        for i,r in enumerate(all_rows):
            pose,ref,top,arm=todo.pop(0).result()
            if i+3<len(all_rows):todo.append(pool.submit(get,all_rows[i+3]))
            assert len(arm)==len(pose)
            initial=torch.from_numpy(ref).cuda().permute(0,3,1,2).float()/255.
            idx,p,b,_,err=model.match(initial,torch.from_numpy(top).cuda(),torch.from_numpy(pose[0,3:6]).cuda())
            with (dest/(key(r)+'.npz')).open('xb')as f:
                np.savez(f,idx=int(idx),translation=p.cpu().numpy(),base=b.cpu().numpy(),error=float(err),arm=arm)
            if i%60==0:print(i,len(pose),float(err),round(time.monotonic()-t,3))
    print('registered',len(all_rows),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

