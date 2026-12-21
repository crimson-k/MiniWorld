"""Re-fit RGB restoration from scratch. GT images and foreground labels enter the loss only."""
import os, sys, math, time, json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from rgb_io import D, R, X, rows, key, pred, length, read_video, robot, sha
from net_rgb import CameraRestorer

def pack(part,step,count,dry):
    root=X/('train_C'+str(step))
    pool=[r for r in rows(part) if pred(root,r).is_file()][:count]
    assert len(pool)==count and all(r['split']=='train' for r in pool)
    if dry:
        pool=sorted(pool,key=length,reverse=True)[:2]
    starts=np.cumsum([0]+[(length(r)+3)//4 for r in pool])
    frames=torch.empty((int(starts[-1]),240,320,11),dtype=torch.uint8,device='cuda')
    labels=torch.empty(int(starts[-1]),dtype=torch.long,device='cuda')
    first=torch.empty((len(pool),240,320,3),dtype=torch.uint8,device='cuda')
    def load(r):
        ids=range(0,length(r),4)
        src=read_video(pred(root,r),ids)
        gt=read_video(D/r['video'],ids)
        fk=robot(r,ids)
        # Only the training split has these labels. No object pixels, masks or codes are passed to forward().
        with np.load(Path(os.environ['scene'])/'gt'/(key(r)+'.npz'),allow_pickle=False) as f:
            label=f['x'][...,7:8].copy()
        assert label.shape==(len(ids),240,320,1)
        return np.concatenate([src,fk,gt,label],axis=3)
    with ThreadPoolExecutor(3) as tp:
        stream={}
        for i in range(min(4,len(pool))):stream[i]=tp.submit(load,pool[i])
        for i,r in enumerate(pool):
            block=stream.pop(i).result()
            if i+4<len(pool):stream[i+4]=tp.submit(load,pool[i+4])
            lo,hi=starts[i:i+2]
            frames[lo:hi].copy_(torch.from_numpy(block))
            labels[lo:hi]=i
            first[i].copy_(frames[lo,:,:,7:10])
    print('Loaded',part,step,len(pool),len(frames),flush=True)
    return frames,first,labels,[key(r) for r in pool]

def batch(ds,idx):
    frames,first,labels,_=ds
    def side(delta):
        j=(idx+delta).clamp(0,len(frames)-1)
        j=torch.where(labels[j]==labels[idx],j,idx)
        return frames[j,:,:,:3].permute(0,3,1,2).float()/255
    cur,bot,gt,m=frames[idx].permute(0,3,1,2).float().div_(255).split((3,4,3,1),dim=1)
    anchor=first[labels[idx]].permute(0,3,1,2).float()/255
    return (cur,anchor,bot,side(-1),side(1)),gt,m

def grow(m,k):
    return F.max_pool2d(m,k,1,k//2)
def smooth(t,k):
    return F.avg_pool2d(t,k,1,k//2,count_include_pad=False)
def gray(x):
    return x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:3]*.299
def roughness(x):
    y=gray(x)
    return y-smooth(y,5)
def diff_loss(x,y,wt):
    d=x-y
    def phi(v):return torch.sqrt(v*v+.000016)-.004
    color=(phi(d)*wt).sum()
    edge=(phi(d[:,:,:,1:]-d[:,:,:,:-1])*wt[:,:,:,1:]).sum()+(phi(d[:,:,1:]-d[:,:,:-1])*wt[:,:,1:]).sum()
    return (color+.36*edge)/(wt.sum()*3+1)
def loss(rec,seg,gt,m,arm):
    # The original hybrid/fidelity objective without any weight from a predicted object render.
    y=gray(rec)
    pred=y+F.interpolate(F.avg_pool2d(rec-y,2),scale_factor=2,mode='nearest')
    pl=grow(m,9)
    boundary=grow(m,5)+grow(-m,5)
    w=1+pl*1.8
    log=torch.log1p(((gt-pred).square()*w).mean((1,2,3))/.00006).mean()
    weighted=diff_loss(pred,gt,w)
    detail=diff_loss(rec,gt,.01+m+boundary*.6)
    masks=F.binary_cross_entropy_with_logits(seg,m,pos_weight=seg.new_tensor([8.]))
    focus=m+boundary*.4
    a,b=roughness(rec),roughness(gt)
    aa=F.avg_pool2d(a.abs()*focus,6)
    bb=F.avg_pool2d(b.abs()*focus,6)
    amp=(aa-bb).abs().sum()/F.avg_pool2d(focus,6).sum().clamp_min(1)
    signed=(((a.abs()-b.abs())*focus).sum((1,2,3))/focus.sum((1,2,3)).clamp_min(1)).abs().mean()
    def response(image):
        y=gray(image)
        dx=y[:,:,1:-1,2:]-y[:,:,1:-1,:-2]
        dy=y[:,:,2:,1:-1]-y[:,:,:-2,1:-1]
        mag=F.pad(torch.sqrt(dx.square()+dy.square()+1e-5),(1,1,1,1),mode='replicate')
        return mag,torch.sigmoid((mag-.087)*48)
    pg,px=response(rec)
    gg,gx=response(gt)
    valid=(pl+grow(-m,9))*(1-(arm>0).float()*(1-m))
    missed=(gx*(1-grow(px,3))*valid).sum()/(gx*valid).sum().clamp_min(1.)
    extra=(px*(1-grow(gx,3))*valid).sum()/(px*valid).sum().clamp_min(1.)
    strength=((grow(pg,3)-grow(gg,3)).abs()*valid).sum()/valid.sum().clamp_min(1.)
    basic=.32*log+6*weighted+1.6*detail+.04*masks+3*(amp+signed)+.18*(missed+extra)+.50*strength
    def bands(image):
        t=gray(image)
        return torch.cat([t-smooth(t,3),t-smooth(t,5)],1)
    def reduce(d,weight):return (d*weight).sum()/weight.sum().clamp_min(1)
    area=m+.01
    truth,now=bands(gt),bands(rec)
    contrast=F.avg_pool2d((truth.abs()-now.abs())*area,8,8).abs().sum()/F.avg_pool2d(area,8,8).sum().clamp_min(1)
    grad=reduce((truth-now).abs(),F.avg_pool2d(area,3,1,1))
    strong=reduce(F.relu(truth.abs()*1.02-now.abs()),area)
    fidelity=reduce((rec-gt).abs(),grow(m,5)+.015)
    return basic+1.2*contrast+.35*grad+strong*.45+1.05*fidelity

@torch.inference_mode()
def validate(net,ds):
    entries=[]
    def psnr(x,y,w=None):
        d=(x-y).square().mean(1,keepdim=True)
        if w is None:return -10*d.mean((1,2,3)).clamp_min(1e-10).log10()
        n=w.sum((1,2,3))
        return -10*torch.where(n>120,(d*w).sum((1,2,3))/n,torch.nan).clamp_min(1e-10).log10()
    for idx in torch.arange(0,len(ds[0]),3,device='cuda').split(20):
        args,gt,m=batch(ds,idx)
        with torch.autocast('cuda',torch.bfloat16):rec=net(*args)[0].clamp(0,1)
        def energy(x):return (roughness(x).abs()*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
        entries.append(torch.stack((psnr(args[0],gt),psnr(rec,gt),psnr(rec,gt,grow(m,9)),energy(rec),energy(gt)),1))
    return torch.cat(entries).nanmean(0).cpu().numpy()

def main():
    torch.set_num_threads(2)
    torch.manual_seed(231)
    dry=sys.argv[1]=='probe'
    n=7700
    R.mkdir(exist_ok=True)
    model=CameraRestorer().cuda().to(memory_format=torch.channels_last)
    ema=deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),.00023,weight_decay=.001,fused=True)
    def state(m):return list(m.parameters())+[x for x in m.buffers() if x.dtype==torch.float]
    a,b=state(model),state(ema)
    train=pack('fit',4000,240,dry)
    alt=pack('fit',3000,96,dry)
    dev=[pack('dev',s,48,dry) for s in [3000,4000]]
    if not dry:
        assert set(alt[-1])<=set(train[-1])
        assert not(set(train[-1])&set(dev[0][-1]))
        assert [len(d[0]) for d in [train,alt,*dev]]==[11943,4710,2398,2398]
    best=-1
    t=time.time()
    summary=[]
    for i in range(1,(3 if dry else n)+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00028*min(1.,i/160)*(.10+.90*(math.cos(math.pi*i/n)+1)/2)
        ds=alt if i%3==0 else train
        idx=torch.randint(len(ds[0]),(16,),device='cuda')
        args,gt,m=batch(ds,idx)
        with torch.autocast('cuda',torch.bfloat16):
            rec,seg=model(*args)
            val=loss(rec,seg,gt,m,args[2][:,3:4])
        val.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.3,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.007,2/(2+i)))
        if i in [1,250,n] or i%700==0 or (dry and i==3):
            v=np.stack([validate(ema,d) for d in dev])
            d=v[:,1]+.36*v[:,2]-np.abs(v[:,3]/v[:,4]-1)*3.5
            score=float(d.mean()+.25*d.min())
            assert np.isfinite(score)
            print(i,'loss',round(float(val.detach()),5),'dev',v.round(4).tolist(),'s/step',round((time.time()-t)/i,4),flush=True)
            if score>best:
                best=score
                tmp=R/'restorer.writing'
                torch.save(dict(net=ema.state_dict(),step=i,score=score,version='rgb_fk_24_v1',seed=231),tmp)
                tmp.replace(R/('probe.pt' if dry else 'restorer.pt'))
            summary.append(dict(step=i,validation=v.tolist(),selection=score,loss=float(val.detach())))
            if not dry:
                (R/'training.json').write_text(json.dumps(dict(seed=231,train=train[-1],auxiliary=alt[-1],dev=dev[0][-1],updates=summary),indent=2))
    print('finished',round(torch.cuda.max_memory_allocated()/2**20),'MiB',flush=True)
if __name__=='__main__':main()
