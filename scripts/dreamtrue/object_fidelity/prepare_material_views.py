"""Calibrated fitting views for a neural material prior. Uses masked training photos, no assets."""
from pose_correspondences import coordinate,VisualPrior
from render_training_volumes import pack
from fit_camera_measurement import measurements
from fit_texel_canonical import cache,root,train_examples,key,nframes
from common import S
import torch,time,sys,numpy as np
from concurrent.futures import ThreadPoolExecutor
@torch.inference_mode()
def run(tag,probe):
    torch.set_num_threads(1)
    prior=VisualPrior('softPhotos')
    st=torch.load(root/'softPhotos.pt',weights_only=False,map_location='cpu')
    group={k:i for k,i in zip(st['keys'],np.repeat(st['mapping'],2))}
    records=sorted(train_examples(),key=nframes,reverse=True)
    keys=list(map(key,records))
    assert len(keys)==432 and set(group)==set(keys)
    if probe:keys=keys[:4]
    def work(k):
        with np.load(cache/'capture_texel_fit'/(k+'.npz'))as f:
            prop=f['origin'];target=f['target']
        return prop,target
    frames=[];counts=[];subject=[];t=time.monotonic()
    with ThreadPoolExecutor(2)as pool:
        todo=[pool.submit(work,k)for k in keys[:3]]
        for i,k in enumerate(keys):
            origin,y=todo.pop(0).result()
            if i+3<len(keys):todo.append(pool.submit(work,keys[i+3]))
            frames.append(origin);counts.append(len(y));subject.extend([group[k]]*len(y))
    total=sum(counts)
    pose=measurements((total,keys));p=pose[:,:3];view=pose[:,3:].reshape(-1,3,3)
    corners=torch.tensor(np.concatenate(frames),device='cuda',dtype=torch.float)
    codes=torch.tensor(subject,device='cuda',dtype=torch.long)
    print('training rays',len(keys),total,round(time.monotonic()-t,2))
    rays=torch.empty((21412,128,128,6),dtype=torch.uint8,device='cuda')
    for j,i in enumerate(torch.arange(total,device='cuda').split(24)):
        coord=coordinate(128,128,p.device)[None]+corners[i,None]
        vol=prior.render(codes[i],p[i],view[i],coord,80)
        rays[i]=pack(vol.view(-1,128,128,5).permute(0,3,1,2))
        if j%160==0:print(j,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    filename=cache/(tag+('_trial'if probe else '')+'.npz')
    with filename.open("xb")as out:
        np.savez(out,keys=keys,pose=pose.cpu().numpy(),origin=corners.cpu().numpy(),learned_index=codes.cpu().numpy(),counts=counts,projection=rays[:total].cpu().numpy())
    print('complete',round(time.monotonic()-t,2))
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

