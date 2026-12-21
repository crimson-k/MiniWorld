"""Train on actual training images only. Development pairs are always scene-disjoint."""
from pathlib import Path as P
import time,os,json,sys,math,numpy as np
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.nn import functional as F
from rgb_io import rows,key,length
from latent_reader import LatentReader,analyze
R=P(os.environ["mem"])
C=P(os.environ["mc"])
G=P(os.environ["scene"])/'gt'
def pack(part,dry):
    data=rows(part)
    if dry:
        data=sorted([r for r in data if (C/'gt'/(key(r)+'.npy')).is_file()],key=length,reverse=True)[:8]
    assert data
    offsets=np.cumsum([0]+[(length(r)+3)//4 for r in data])
    N=int(offsets[-1])
    x=torch.empty((N,48,15,20),device='cuda',dtype=torch.float16)
    y=torch.empty((N,2,60,80),device='cuda',dtype=torch.float16)
    anchor=torch.empty(N,device='cuda',dtype=torch.long)
    def load(r):
        with np.load(G/(key(r)+'.npz'),allow_pickle=False) as f:labels=f['x'][...,7:9].copy()
        z=np.load(C/'gt'/(key(r)+'.npy'),allow_pickle=False)
        return torch.from_numpy(z),torch.from_numpy(labels)
    with ThreadPoolExecutor(3) as tp:
        q={}
        for j in range(min(len(data),4)):q[j]=tp.submit(load,data[j])
        for j,r in enumerate(data):
            a,b=q.pop(j).result()
            if j+4<len(data):q[j+4]=tp.submit(load,data[j+4])
            lo,hi=offsets[j:j+2]
            x[lo:hi].copy_(a)
            y[lo:hi]=F.avg_pool2d(b.cuda().permute(0,3,1,2).float()/255,4,4)
            anchor[lo:hi]=lo
    print(part,len(data),N)
    return x,y,anchor

def samples(d,ids,aug):
    x,y,anchor=d
    a=anchor[ids]
    v=x[ids].float()
    p=x[torch.maximum(ids-1,a)].float()
    f=x[a].float()
    m=y[ids].float()
    if aug:
        shape=(len(v),1,1,1)
        rnd=lambda:torch.rand(shape,device=v.device)
        # Negative examples match a poor historical observation, not future image content.
        strength=(rnd()>.77).float()*(.48+.42*rnd())
        corrupt=(rnd()>.50)
        mix=torch.where(corrupt,F.avg_pool2d(v,3,1,1,count_include_pad=False),torch.roll(v,1,3))
        v=v+(mix-v)*strength
        v=v+torch.randn_like(v)*rnd()*.10
        p=torch.where(rnd()<.08,v,p)
        f=torch.where(rnd()<.05,torch.zeros_like(f),f)
        quality=(strength==0).float()
    else:quality=1.
    label=torch.cat([m,m[:,:1]*quality],1)
    return (v,p,f),label

def cost(z,y):
    p=z.sigmoid()
    bce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
    focal=bce*(1+9*y)*(.1+(p-y).abs())
    dice=(2*(p*y).sum((2,3))+1)/((p+y).sum((2,3))+1)
    return 3*focal.mean()+1-dice.mean()

@torch.inference_mode()
def validate(net,data):
    res=[]
    for ids in torch.arange(len(data[0]),device='cuda').split(128):
        args,y=samples(data,ids,False)
        with torch.autocast('cuda',torch.bfloat16):z=net(*args)
        p=(z.sigmoid()>.5).float()
        q=(y>.5).float()
        def add(v):return v.sum((2,3))
        actual=(add(y[:,0:1])/add(y[:,1:2]).clamp_min(9))[:,0]
        iou=add(p*q)/(add(torch.maximum(p,q))).clamp_min(1)
        l,score,_=analyze(z)
        res.append(torch.cat([iou,actual[:,None],score[:,None],add(y[:,1:2])],1))
    v=torch.cat(res).cpu().numpy()
    ok=v[:,5]>9
    vis=np.round(v[ok,:3].mean(0),4).tolist()
    r=v[:,3]
    q=v[:,4]
    a=(r<.45)&ok
    b=(r>.80)&ok
    val=[]
    for t in [.38,.45,.50,.55,.60,.65,.70,.75]:
        false=float((q[a]>=t).mean()) if a.any() else 0.
        recall=float((q[b]>=t).mean()) if b.any() else 0.
        val.append(dict(t=t,write_if_occluded=false,write_if_visible=recall))
    return dict(iou=vis,quality=np.round(np.quantile(q,[.05,.25,.5,.9]),3).tolist(),counts=[int(a.sum()),int(b.sum())],operating=val)

def main():
    dry=sys.argv[1]=='probe'
    torch.set_num_threads(2)
    torch.manual_seed(811)
    train,dev=rows('fit'),rows('dev')
    assert [len(train),len(dev)]==[432,48]
    assert not (set(r['pair']for r in train)&set(r['pair']for r in dev))
    a=pack('fit',dry);b=pack('dev',dry)
    net=LatentReader().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    state=lambda n:list(n.parameters())+[v for v in n.buffers() if v.dtype==torch.float]
    u,w=state(net),state(ema)
    opt=torch.optim.AdamW(net.parameters(),.0006,fused=True,weight_decay=.005)
    N=4500
    entries=[];best=-100;start=time.time()
    for i in range(1,(4 if dry else N)+1):
        x,y=samples(a,torch.randint(len(a[0]),(128,),device='cuda'),True)
        opt.param_groups[0]['lr']=.00062*min(1,i/110)*(.09+.91*(1+math.cos(math.pi*i/N))/2)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):loss=cost(net(*x),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(w,u,max(.012,2/(2+i)))
        if i%500==0 or i==150 or dry and i==4:
            v=validate(ema,b)
            select=lambda row:row['write_if_visible']-1.6*row['write_if_occluded']
            work=max(v['operating'],key=select)
            score=float(np.mean(v['iou'])+.08*select(work))
            print(i,round(float(loss),5),v['iou'],v['counts'],v['quality'],work,round(time.time()-start,2))
            if score>best:
                best=score
                tmp=R/'reader.writing'
                torch.save(dict(step=i,net=ema.state_dict(),gate=work['t'],dev=v),tmp)
                tmp.replace(R/('probe_reader.pt' if dry else 'reader.pt'))
            entries.append(dict(step=i,validation=v,loss=float(loss),selection=score))
            if not dry:(R/'reader_training.json').write_text(json.dumps(dict(fit=list(map(key,train)),dev=list(map(key,dev)),log=entries),indent=2))
    print('done',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
