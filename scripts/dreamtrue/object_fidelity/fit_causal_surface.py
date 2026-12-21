"""Fit the first-frame surface correspondence model on the fixed fitting subset."""
import os,sys,math,time,copy
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import read_rows,key,nframes,S
from causal_surface import Surface
from prepare_surface_labels import train_examples,root as labels,native

root=Path(os.environ['runroot'])
def loadset(probe,limit=432):
    full=train_examples()
    rows=sorted(full,key=lambda r:(not (native/(key(r)+'.npz')).exists(),-nframes(r)))[:limit]
    names=[key(r)for r in rows]
    sizes=[(nframes(r)+3)//4 for r in rows]
    n=sum(sizes)
    # Pool images and loss-only labels separately. Maximum allocation is identical in the trial.
    buf=torch.zeros((n,240,320,15),device='cuda',dtype=torch.uint8)
    uv=torch.zeros((n,240,320,3),device='cuda',dtype=torch.int16)
    first=torch.zeros((len(rows),240,320,3),device='cuda',dtype=torch.uint8)
    group=torch.zeros(n,device='cuda',dtype=torch.long)
    cache=labels/('trial'if probe else 'fit')
    def read(i):
        with np.load(cache/(names[i]+'.npz'),allow_pickle=False)as f:
            assert f['images'].shape[0]==sizes[i]
            return np.concatenate([f['images'],f['gt'],f['masks']],3),f['uv'],f['ref']
    ids=[i for i,j in enumerate(names)if (cache/(j+'.npz')).exists()]
    assert len(ids)>1 and (probe or len(ids)==len(rows)),len(ids)
    seen=0;t=time.monotonic()
    with ThreadPoolExecutor(3)as exe:
        tasks=[exe.submit(read,i)for i in ids[:4]]
        for j,i in enumerate(ids):
            block,xy,reference=tasks.pop(0).result()
            if j+4<len(ids):tasks.append(exe.submit(read,ids[j+4]))
            sl=slice(seen,seen+len(block))
            buf[sl].copy_(torch.from_numpy(block))
            uv[sl].copy_(torch.from_numpy(xy))
            first[i].copy_(torch.from_numpy(reference))
            group[sl]=i
            seen+=len(block)
    print('cached',len(ids),seen,n,round(time.monotonic()-t,3),'seconds',flush=True)
    return buf,first,group,uv,seen,names

def sample(ds,batch):
    buf,first,group,uv,n,_=ds
    idx=torch.randint(n,(batch,),device='cuda')
    x=buf[idx].permute(0,3,1,2).float().div_(255.)
    ref=first[group[idx]].permute(0,3,1,2).float().div_(255.)
    current,prev,arm,gt,mask=x.split([3,3,4,3,2],1)
    xy=uv[idx].permute(0,3,1,2).float()
    return (current,ref,arm,prev),gt,mask,xy
def mean(x,w):
    return (x*w).sum()/(w.sum().clamp_min(1.)*x.shape[1])
def role(x):return x.abs().mean(1,keepdim=True)
def photo(y,gt,focus):
    e=y-gt
    w=.026+focus
    rgb=mean(e.abs(),w)
    grad=mean((e[:,:,1:]-e[:,:,:-1]).abs(),w[:,:,1:])+mean((e[:,:,:,1:]-e[:,:,:,:-1]).abs(),w[:,:,:,1:])
    return 15*rgb+3*grad

def objectives(y,aux,inp,gt,mask,xy):
    logit,uv,m,a,b,warp=aux
    current,ref,arm,prev=inp
    ok=xy[:,2:]
    vis,full=mask.split(1,1)
    focus=F.max_pool2d(full,9,1,4)
    target=xy[:,:2]/32.
    mapped=(uv+1)*uv.new_tensor([160.,120.])[None,:,None,None]-.5
    occ=torch.cat([mask,ok],1)
    seg=F.binary_cross_entropy_with_logits(m,occ,reduction='none')
    seg=mean(seg,.025+focus)
    pix=mean(torch.log1p((mapped-target).abs()),ok)
    weights=F.avg_pool2d(ok,8,8)
    labels=F.avg_pool2d(target*ok,8,8)/weights.clamp_min(1e-6)
    ix=(labels[:,0]+.5).div(8).long().clamp(0,39)
    iy=(labels[:,1]+.5).div(8).long().clamp(0,29)
    nll=F.cross_entropy(logit.transpose(1,2),(ix+40*iy).flatten(1),reduction='none')
    nll=mean(nll.view_as(weights),weights)
    keep=(1-(F.avg_pool2d(role(gt-ref),5,1,2)-.007)/.027).clamp(0,1)
    stay=mean(F.binary_cross_entropy_with_logits(a,keep,reduction='none'),.10+focus)
    preferred=(.5+12*(role(current-gt)-role(warp.detach()-gt))).clamp(.01,.99)
    read=mean(F.binary_cross_entropy_with_logits(b,preferred,reduction='none'),ok)
    rgb=photo(y,gt,focus)
    loss=rgb+.45*seg+.14*pix+.065*nll+.14*stay+.07*read
    return loss,(rgb,seg,pix,nll,stay)

def run(tag,steps,batch,probe):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    net=Surface().cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.0006,weight_decay=.001,fused=True)
    ds=loadset(probe)
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.0006*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            pred,aux=net(*inp)
            loss,log=objectives(pred,aux,inp,labeled,masks,xy)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(loss.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=avg.state_dict(),step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

