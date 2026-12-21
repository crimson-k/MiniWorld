"""Construct *training-only* aligned examples of Wan reconstruction loss.
The predicted crop origin comes from MiniWorld-C; target geometry never enters
the packet. Train and development episodes are disjoint from the held-out set.
"""
from pathlib import Path as P
import json,os,sys,time
import numpy as np
import torch
from rgb_io import rows,key,length,O
from miniworld.vae.codec import load_wan22_vae
from concurrent.futures import ThreadPoolExecutor
cache=P(os.environ['mc'])
folder=cache/'four_frame_training_input'
def input_pair(item):
    part,r=item
    assert r['split']=='train' and part in ('fit','dev')
    name=key(r)
    with np.load(cache/(part+'_C4000_s'+('4' if part=='fit' else '1'))/(name+'.npz'))as z:
        bounds=z['rect'][1::1 if part=='fit'else 4]
    latent=np.load(cache/'gt'/(name+'.npy'),allow_pickle=False)
    assert (len(bounds)==len(latent)==(length(r)+3)//4)
    return torch.from_numpy(latent),torch.from_numpy(bounds.astype(np.int64)),name

def write(x):
    path,px=x
    tmp=path.with_suffix('.writing.npy')
    np.save(tmp,px,allow_pickle=False);tmp.replace(path)

@torch.inference_mode()
def main():
    global folder
    assert sys.argv[1] in ('probe','run')
    mixed='--mixed' in sys.argv
    pilot_folder=folder
    if mixed:folder=cache/'four_frame_training_bfloat16'
    probe=sys.argv[1]=='probe'
    torch.set_num_threads(1)
    allrows=sorted([(p,r)for p in ('fit','dev')for r in rows(p)],key=lambda s:length(s[1]),reverse=True)
    assert len(allrows)==480 and not(set(r['pair']for p,r in allrows)&set(r['pair']for r in rows('test')))
    folder.mkdir(exist_ok=True)
    subset=[item for item in allrows if item[0]=='dev' or (cache/'native_train_C4000'/(key(item[1])+'.npz')).exists()]
    assert len(subset)==144
    # Paired pilot corpus, chosen deterministically before seeing model performance.
    # Four fit and one development pair per task. The real C evaluation uses all 48.
    selected=set()
    for p,count in [('fit',4),('dev',1)]:
        for task in sorted(set(r['task']for _,r in subset)):
            pairs=sorted({r['pair']for tag,r in subset if tag==p and r['task']==task})
            selected.update(pairs[:count])
    subset=[(p,r)for p,r in subset if r['pair']in selected]
    assert len(subset)==60
    work=allrows[:4]if probe else [s for s in subset if not(folder/(key(s[1])+'.npy')).exists()]
    cfg=json.load(open(O/'4000step/C/launch.json'))['args']
    vae=load_wan22_vae(dict(vae_checkpoint=cfg[cfg.index('--vae_checkpoint')+1]))
    if mixed:
        vae.dtype=torch.bfloat16
        vae.model.to(dtype=torch.bfloat16)
        torch.nn.utils.convert_conv3d_weight_memory_format(vae.model, torch.channels_last_3d)
    start=time.monotonic()
    print('clips',len(work),flush=True)
    block=4;complete=0
    with ThreadPoolExecutor(1)as bg:
        todo={j:bg.submit(input_pair,item)for j,item in enumerate(work[:block])}
        pending=[]
        for j in range(0,len(work),block):
            batch=[todo.pop(k).result()for k in range(j,min(j+block,len(work)))]
            for k in range(j+block,min(j+2*block,len(work))):todo[k]=bg.submit(input_pair,work[k])
            latents,coords,names=zip(*batch)
            n=len(names);T=max(map(len,latents))
            def pad(a):return torch.cat((a,a[-1:].expand(T-len(a),*a.shape[1:])),0)
            z=torch.stack(list(map(pad,latents))).transpose(1,2).float().cuda()
            xy=torch.stack(list(map(pad,coords))).cuda()
            ar=torch.arange(128,device='cuda')
            v=torch.arange(n,device='cuda')[:,None,None,None,None]
            out=torch.empty((n,T,4,128,128,3),dtype=torch.uint8,device='cuda')
            vae.decode_stream_begin()
            for q in range(0,T,8):
                chunk=z[:,:,q:q+8].contiguous()
                rgb=vae.decode_stream_step(chunk)
                nt=chunk.shape[2]
                assert rgb.shape==(n,3,4*nt-(3 if q==0 else 0),240,320)
                if not q:rgb=torch.cat((rgb[:,:,:1].expand(-1,-1,3,-1,-1),rgb),2)
                rgb=rgb.permute(0,2,3,4,1).unflatten(1,(nt,4))
                point=xy[:,q:q+nt,None,None,None,:]
                x=point[...,0]+ar[None,None,None,None,:]
                y=point[...,1]+ar[None,None,None,:,None]
                value=rgb[v,torch.arange(nt,device=z.device)[None,:,None,None,None],
                      torch.arange(4,device=z.device)[None,None,:,None,None],y,x]
                out[:,q:q+nt]=value.flip(-1).add(1.).mul(127.5).round_().clamp_(0,255).byte()
            vae.decode_stream_end()
            stack=out.cpu().numpy()
            if probe and mixed:
                for name,x,vv in zip(names,stack,latents):
                    ref=np.load(pilot_folder/(name+'.npy'),mmap_mode='r')
                    err=np.abs(x[:len(vv)].astype('f')-ref.astype('f'))
                    print('precision',name,'MAE',np.mean(err),'PSNR',10*np.log10(255**2/np.mean(err**2)),flush=True)
            for task in pending:task.result()
            pending=[bg.submit(write,(folder/(name+'.npy'),x[:len(vv)]))for name,x,vv in zip(names,stack,latents)]
            complete+=sum(map(len,latents))
            if probe or j%40==0:print(j+n,complete,'groups',round(time.monotonic()-start,2),'sec','MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
        for task in pending:task.result()
    print('finished',len(work),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':main()
