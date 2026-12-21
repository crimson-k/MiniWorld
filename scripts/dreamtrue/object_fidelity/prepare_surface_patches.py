"""Fit-only crop data. Reader inputs and labels are separated before any model call."""
from prepare_surface_labels import root as cache,train_examples,key,nframes,native
from surface_patches import reader,anchor,patches,crop,batchval
import torch,sys,numpy as np,time
from concurrent.futures import ThreadPoolExecutor

def pack(source):
    with np.load(source)as p:
        obs=p['images'];ref=p['ref'];gt=p['gt'];masks=p['masks'];uv=p['uv']
        return obs,ref,gt,masks,uv
def b(x):
    return torch.cat(x,0).permute(0,2,3,1).contiguous().cpu().numpy()
@torch.no_grad()
def make(model,obs,ref,labels,masks,uv):
    x=batchval(obs)
    f=batchval(ref[None])
    c0,r0=anchor(model,f,x[:1,6:10])
    inputs=[];guidance=[];coords=[]
    for xx in x.split(16):
        a,p,_,c=patches(model,xx[:,:3],xx[:,3:6],xx[:,6:10],f.expand(len(xx),-1,-1,-1),r0)
        inputs.append((a*255).round().byte());guidance.append((p*32).round().short());coords.append(c)
    i=torch.cat(coords)
    target=batchval(np.concatenate([labels,masks],3))
    label=crop(torch.from_numpy(uv).cuda().permute(0,3,1,2),i).int()
    xy=label[:,:2]-32*r0[:,:,None,None]
    cond=label[:,2:]*(xy[:,0:1]>=0)*(xy[:,1:2]>=0)*(xy[:,0:1]<4096)*(xy[:,1:2]<4096)
    lab=torch.cat([xy,cond.int()],1)
    return dict(crops=b(inputs),ref=b([(c0*255).round().byte()]),guess=b(guidance),gt=b([(crop(target,i)*255).round().byte()]),uv=b([lab.clamp(-32767,32767).short()]))
def main(probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    model=reader()
    pool=sorted(train_examples(),key=lambda r:-nframes(r))
    if probe:pool=pool[:5]
    dst=cache/('patch_trial'if probe else 'patch_fit')
    dst.mkdir(exist_ok=True)
    todo=[key(r)+'.npz'for r in pool if not(dst/(key(r)+'.npz')).exists()]
    t=time.monotonic()
    with ThreadPoolExecutor(2)as tp:
        tasks=[tp.submit(pack,cache/'fit'/s)for s in todo[:3]]
        for j,s in enumerate(todo):
            val=tasks.pop(0).result()
            if j+3<len(todo):tasks.append(tp.submit(pack,cache/'fit'/todo[j+3]))
            results=make(model,*val)
            with (dst/s).open('xb')as f:np.savez(f,**results)
            if probe or j%50==0:print(j,s,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    print('converted',len(list(dst.glob('*.npz'))),round(time.monotonic()-t,2))
if __name__=='__main__':main('--probe'in sys.argv)

