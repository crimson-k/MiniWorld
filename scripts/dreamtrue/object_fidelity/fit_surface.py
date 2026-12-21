"""Separate object silhouette estimation with RGB-domain degradation and articulated foreground."""
import sys,time,os,math,json
from pathlib import Path as P
import torch, numpy as np
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from rgb_io import rows,key,robot,length,pred,read_video, X
from surface_reader import SurfaceReader

mem=P(os.environ['mem'])
scene=P(os.environ['scene'])
def load(split,probe):
    cases=sorted(rows(split),key=length,reverse=True)
    if probe:cases=cases[:5]
    counts=np.cumsum([0]+[(length(r)+3)//4 for r in cases])
    x=torch.empty((int(counts[-1]),240,320,9),device='cuda',dtype=torch.uint8)
    start=torch.empty(len(x),device='cuda',dtype=torch.long)
    def job(r):
        with np.load(scene/'gt'/(key(r)+'.npz')) as f:arr=f['x']
        # GT RGB is a training example. Synthetic asset channels are never used.
        v=np.concatenate([arr[...,:3],robot(r,range(0,length(r),4)),arr[...,7:9]],axis=3)
        return torch.from_numpy(v)
    with ThreadPoolExecutor(3)as pool:
        req={j:pool.submit(job,r) for j,r in enumerate(cases[:4])}
        for j,r in enumerate(cases):
            lo,hi=counts[j:j+2]
            a=req.pop(j).result()
            if j+4<len(cases):req[j+4]=pool.submit(job,cases[j+4])
            x[lo:hi].copy_(a)
            start[lo:hi]=lo
    print(split,len(x))
    return x,start

def sample(ds,i,aug):
    v,st=ds
    frame,fk,m=(v[i].permute(0,3,1,2).float()/255.).split((3,4,2),1)
    first=v[st[i],:,:,:3].permute(0,3,1,2).float()/255
    if aug:
        u=lambda:torch.rand(len(i),1,1,1,device=i.device)
        cold=(u()>.65)
        soft=F.avg_pool2d(frame,3,1,1,count_include_pad=False)
        blurry=F.interpolate(F.avg_pool2d(frame,3,3),size=(240,320),mode='bilinear',align_corners=False)
        frame=frame+u().pow(.75)*(.85*soft+.15*blurry-frame)+torch.randn_like(frame)*(.012*u())
        fk=torch.where(u()<.20,torch.zeros_like(fk),fk)
        first=torch.where(u()<.15,torch.zeros_like(first),first)
        # Subpixel image motion and gripper deviation are common after rollout.
        theta=torch.zeros(len(i),2,3,device=i.device)
        theta[:,0,0]=theta[:,1,1]=1
        theta[:,:,2]=(torch.rand(len(i),2,device=i.device)-.5)*.067
        grid=F.affine_grid(theta,frame.shape,align_corners=False)
        x=F.grid_sample(torch.cat([frame,m],1),grid,padding_mode='border',align_corners=False)
        frame,m=x[:,:3],x[:,3:]
        rgb_shift=.055*(torch.rand(len(i),3,1,1,device=i.device)-.5)
        frame=(frame+rgb_shift).clamp(0,1)
        first=(first+rgb_shift).clamp(0,1)
    return (frame,first,fk),m

def main():
    probe=sys.argv[1]=='probe'
    torch.manual_seed(556);torch.set_num_threads(2)
    net=SurfaceReader().cuda().to(memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    state=lambda m:list(m.parameters())+[p for p in m.buffers() if p.dtype==torch.float]
    params,keep=state(net),state(ema)
    opt=torch.optim.AdamW(net.parameters(),.0006,weight_decay=.005,fused=True)
    train,dev=[load(s,probe)for s in ['fit','dev']]
    n=3800
    best=-1
    entries=[]
    t=time.time()
    for i in range(1,(3 if probe else n)+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00059*min(1,i/140)*(.12+.88*(1+math.cos(math.pi*i/n))/2)
        inputs,m=sample(train,torch.randint(len(train[0]),(32,),device='cuda'),True)
        with torch.autocast('cuda',torch.bfloat16):
            z=net(*inputs)
            prob=z.sigmoid()
            boundary=F.max_pool2d(m,7,1,3)+F.max_pool2d(-m,7,1,3)
            bce=F.binary_cross_entropy_with_logits(z,m,reduction='none')
            f=(bce*(1+6*m+7*boundary)).mean()
            ratio=(2*(prob*m).sum((2,3))+1)/((prob+m).sum((2,3))+1)
            loss=1-ratio.mean()+1.5*f
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(keep,params,max(.012,2/(i+2)))
        if i in (150,n) or i%400==0 or probe and i==3:
            with torch.inference_mode(),torch.autocast('cuda',torch.bfloat16):
                values=[]
                for ix in torch.arange(0,len(dev[0]),3,device='cuda').split(32):
                    x,m=sample(dev,ix,False)
                    h=(ema(*x).float()>0).float()
                    valid=(m[:,1].sum((1,2))>=128)
                    inter=(h*m).sum((2,3));union=torch.maximum(h,m).sum((2,3))
                    values.append((inter/union.clamp_min(1))[valid])
                r=torch.cat(values).mean(0).tolist()
                print(i,loss.item(),r,time.time()-t)
                score=r[0]+.25*r[1]
                if score>best:
                    best=score
                    t0=mem/'silhouette.writing'
                    torch.save(dict(net=ema.state_dict(),step=i,dev=r),t0)
                    t0.replace(mem/('silhouette_probe.pt' if probe else 'silhouette.pt'))
                entries.append(dict(step=i,loss=loss.item(),iou=r))
                if not probe:(mem/'silhouette_train.json').write_text(json.dumps(entries,indent=2))
    print('peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
