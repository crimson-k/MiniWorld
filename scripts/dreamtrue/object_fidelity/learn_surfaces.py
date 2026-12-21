"""Supervised learning of visual memory. All target channels flow solely to the objective."""
from memory_crops import home,cache,rows,key,length,sha,indices
from surface_memory import SurfaceMemory,avg
from pathlib import Path
import os,sys,numpy as np,time,math,json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import torch
from torch.nn import functional as F

def get_data(part,probe=False):
    assert part in ('fit','dev')
    steps=['4000','3000']
    stride=4 if part=='fit' else 1
    seq=[]
    for s in steps:
        p=cache/(part+'_C'+s+'_s'+str(stride))
        q=cache/(p.name+'_aligned')
        cases=sorted([r for r in rows(part) if (q/(key(r)+'.npz')).is_file()],key=length,reverse=True)
        assert len(cases)==({'4000':432,'3000':96}[s] if part=='fit' else 48),(q,len(cases))
        if probe:cases=cases[:4]
        seq.extend([(p,q,r)for r in cases])
    def job(data):
        p,q,r=data
        name=key(r)+'.npz'
        ids=np.arange(0,length(r),4)//stride
        with np.load(p/name)as f:
            now=f['crop'][ids+1]
            rect=f['rect'][ids+1].astype(np.int64)
        with np.load(q/name)as f:
            refs=f['pairs'][ids]
            assert (f['bank'][ids]<=ids[:,None]).all()
        # Index GT using the box predicted by the reader. No labels alter an input, a crop or a selection.
        with np.load(Path(os.environ['scene'])/'gt'/name)as f:
            data=f['x']
            assert len(data)==len(ids)
            y=rect[:,1,None,None]+np.arange(128)[None,:,None]
            x=rect[:,0,None,None]+np.arange(128)[None,None,:]
            gt=data[np.arange(len(rect))[:,None,None],y,x]
        target=np.concatenate((gt[...,:3],gt[...,7:8]),-1)
        obs=torch.from_numpy(now).permute(0,3,1,2)
        bank=torch.from_numpy(refs).flatten(1,2)
        label=torch.from_numpy(target).permute(0,3,1,2)
        return torch.cat((obs,bank,label),1)
    lens=np.cumsum([0]+[(length(r)+3)//4 for _,_,r in seq])
    arr=torch.empty((int(lens[-1]),30,128,128),device='cuda',dtype=torch.uint8)
    with ThreadPoolExecutor(3)as pool:
        tasks={j:pool.submit(job,e)for j,e in enumerate(seq[:5])}
        for j in range(len(seq)):
            a=tasks.pop(j).result()
            if j+5<len(seq):tasks[j+5]=pool.submit(job,seq[j+5])
            arr[lens[j]:lens[j+1]].copy_(a)
    print(part,len(seq),len(arr),arr.numel()//2**20)
    return arr

def split(arr,ix):
    x,bank,t=arr[ix].float().div_(255).split((6,20,4),1)
    return x,bank.unflatten(1,(4,5)),t[:,:3],t[:,3:]

def augment(x,ref,y,m,grain):
    b=len(y)
    rnd=lambda *a:torch.rand(*a,device=x.device)
    if grain:
        # Synthetic loss of fine detail. The intact generated surface itself is used only as target.
        # Actual history is used as-is, without creating an artificial exact-match memory.
        syn=rnd(b,1,1,1)<.44
        rgb=x[:,:3]
        strength=.25+.72*rnd(b,1,1,1)
        delta=avg(avg(rgb,3),5)-rgb
        cloud=torch.rand(b,1,6,6,device=x.device)
        cloud=(F.interpolate(cloud,(128,128),mode='bilinear',align_corners=False)*2).clamp(0,1)
        aug=rgb+(delta*strength*cloud+.009*torch.randn_like(rgb))*x[:,3:4]
        y=torch.where(syn,rgb,y)
        m=torch.where(syn,x[:,3:4],m)
        x=torch.cat((torch.where(syn,aug.clamp(0,1),rgb),x[:,3:]),1)
    active=rnd(b,1,1,1,1)
    banks=(rnd(b,4,1,1,1)>.09)&(active>.12)
    banks[:,1:]&=(active>.25)
    return x,ref*banks,y,m

def grad(y):
    dx=y[:,:,:,1:]-y[:,:,:,:-1]
    dy=y[:,:,1:,:]-y[:,:,:-1,:]
    return torch.cat((F.pad(dx,(0,1)),F.pad(dy,(0,0,0,1))),1)

def objective(p,target,m,x,grain):
    out,w,wl,mask=p
    cur=x[:,:3]
    # Down-weight ambiguous disagreements with the real trajectory; keep the model's own position.
    region=F.max_pool2d(x[:,3:4],7,1,3)
    weight=region*(.22+.78*m)
    agree=torch.exp(-5*avg((target-cur).abs().mean(1,keepdim=True),7))
    w=weight*(.07+.93*agree)
    mean=lambda a:(w*a.mean(1,keepdim=True)).sum()/w.sum().clamp_min(1)
    rgb=mean((out-target).abs())
    g=grad(out);t=grad(target)
    edge=mean((g-t).abs())
    spread=mean((avg(g.abs(),7)-avg(t.abs(),7)).abs())
    remain=((out-cur).abs()*(1-m)).sum()/region.sum().clamp_min(1)
    seg=F.binary_cross_entropy_with_logits(mask,m)
    loss=rgb+(.48 if grain else .34)*edge+(.93 if grain else .12)*spread+.04*remain+.009*seg
    return loss*35.

@torch.inference_mode()
def validate(net,dev):
    a=[]
    for ix in torch.arange(0,len(dev),5,device='cuda').split(32):
        x,h,y,m=split(dev,ix)
        with torch.autocast('cuda',torch.bfloat16):out,w,_,_=net(x,h)
        active=m*x[:,3:4]
        def error(v):
            pix=(v-y).abs().mean(1,keepdim=True)
            d=(grad(v)-grad(y)).abs().mean(1,keepdim=True)
            power=(avg(grad(v).abs(),7)-avg(grad(y).abs(),7)).abs().mean(1,keepdim=True)
            return [pix,d,power]
        items=error(out)+error(x[:,:3])+[w[:,:1],w[:,1:].sum(1,keepdim=True)]
        a.append(torch.stack([(i*active).sum()for i in items]+[active.sum()]))
    z=torch.stack(a).sum(0)
    return (z[:-1]/z[-1]).tolist()

def main():
    name,phase=sys.argv[1:3]
    assert name in ('plain','grain')
    grain=name=='grain'
    probe=phase=='probe'
    torch.set_num_threads(1)
    torch.manual_seed(626)
    torch.backends.cudnn.allow_tf32=True
    t=time.time()
    train,dev=[get_data(part,probe)for part in ('fit','dev')]
    print('loaded',time.time()-t)
    net=SurfaceMemory().cuda().to(memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    state=lambda m:list(m.parameters())+[v for v in m.buffers() if v.dtype==torch.float32]
    weights,copy=state(net),state(ema)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,fused=True,weight_decay=.004)
    curve=[]
    n=5000
    best=float('inf')
    for i in range(1,(8 if probe else n)+1):
        x,b,y,m=augment(*split(train,torch.randint(len(train),(32,),device='cuda')),grain)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00055*min(i/160,1)*(.13+.87*(1+math.cos(i*math.pi/n))/2)
        with torch.autocast('cuda',torch.bfloat16):p=net(x,b)
        loss=objective(p,y,m,x,grain)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(copy,weights,max(.012,2/(i+2)))
        if i==180 or i%500==0 or i==n or probe and i==8:
            vals=validate(ema,dev)
            assert np.isfinite(vals).all() and torch.isfinite(norm)
            score=vals[0]+vals[1]*.75+vals[2]*(1.7 if grain else .25)
            print(i,round(time.time()-t,2),round(loss.item(),5),[round(v*255,4) for v in vals[:6]],vals[-2:])
            curve.append(dict(step=i,loss=loss.item(),dev=vals))
            out=home/('surface_'+name+('_probe' if probe else ''))
            if score<best:
                best=score
                tmp=out.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=i,dev=vals,mode=name,version=1),tmp)
                tmp.replace(out.with_suffix('.pt'))
            out.with_suffix('.json').write_text(json.dumps(curve,indent=2))
    print('peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
