"""Cache preview crops selected by the trained vision locator; fitting examples only."""
from prepare_surface_labels import root as cache,train_examples,key,nframes
from surface_patches import crop,root,batchval
from preview_surface_flow import PreviewFlow
import torch,numpy as np,time,sys
from concurrent.futures import ThreadPoolExecutor

def camera():
    record=torch.load(root/'pixel_direct_2400.pt',map_location='cpu',weights_only=False)
    assert set(record['keys'])==set(key(r)for r in train_examples())
    net=PreviewFlow().cuda().to(memory_format=torch.channels_last).eval()
    net.load_state_dict(record['model'])
    return net
def inputs(r):
    k=key(r)+'.npz'
    with np.load(cache/'fit'/k)as f,np.load(cache/'observation_fit'/k)as g:
        return f['images'],f['ref'],g['origin']

@torch.no_grad()
def make(dry):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    model=camera()
    folder=cache/'direct_fit'
    folder.mkdir(exist_ok=True)
    rows=sorted(train_examples(),key=nframes,reverse=True)
    todo=[r for r in rows if not (folder/(key(r)+'.npz')).exists()]
    t=time.monotonic()
    if dry:todo=todo[:3]
    with ThreadPoolExecutor(2)as pool:
        queue=[pool.submit(inputs,r)for r in todo[:3]]
        for j,r in enumerate(todo):
            seq,ref,orig=queue.pop(0).result()
            if j+3<len(todo):queue.append(pool.submit(inputs,todo[j+3]))
            x=batchval(seq);f=batchval(ref[None]);corner=torch.from_numpy(orig).cuda().long()
            preds=[]
            for k in torch.arange(len(x),device=x.device).split(16):
                with torch.autocast('cuda',torch.bfloat16):
                    y=model.integrate(x[k,:3],f.expand(len(k),-1,-1,-1),x[k,6:10],x[k,3:6],1)
                preds.append(crop(y,corner[k]))
            pixels=torch.cat(preds,0).permute(0,2,3,1).clamp(0.,1.).mul(255).round().byte().cpu().numpy()
            with (folder/(key(r)+'.npz')).open('xb')as p:np.savez(p,generated=pixels)
            if dry or j%60==0:print(j,key(r),round(time.monotonic()-t,3),torch.cuda.max_memory_reserved()//1048576)
    print('complete',len(list(folder.glob('*.npz'))),round(time.monotonic()-t,2))
if __name__=='__main__':make('--probe'in sys.argv)

