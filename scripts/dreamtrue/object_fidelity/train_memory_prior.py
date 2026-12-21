"""Self-supervised camera inversion on fit RGB. GT masks only weight a training loss.
Unlike matching generated frames to a distant target, every sharp teaching pixel is in
the same position as the intentionally degraded sample. The dev variants never see GT.
"""
import sys,os,time,math,json
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import torch,numpy as np
from torch.nn import functional as F
from rgb_io import key,rows,sha,length
from memory_prior import TexturePrior,pool

home=P(os.environ['mem'])
source=P(os.environ['mc'])
target=P(os.environ['scene'])

def load(part):
    assert part in ('fit','dev')
    items=sorted(rows(part),key=length,reverse=True)
    stride=4 if part=='fit'else 1
    def gather(r):
        name=key(r)+'.npz'
        assert r['split']=='train'
        with np.load(source/(part+'_C4000_s'+str(stride))/name)as f:
            boxes=f['rect'][1::4//stride].astype(np.int64)
            now=f['crop'][1::4//stride,:,:,:3]
        with np.load(target/'gt'/name)as f:gt=f['x']
        h,w=np.mgrid[0:128,0:128]
        c=gt[np.arange(len(gt))[:,None,None],boxes[:,1,None,None]+h,boxes[:,0,None,None]+w]
        assert len(gt)==len(now)
        return torch.from_numpy(np.concatenate((c[...,:3],now,c[...,7:8]),-1))
    t=time.monotonic()
    stops=np.cumsum([0]+[(length(x)+3)//4 for x in items])
    data=torch.empty((int(stops[-1]),128,128,7),dtype=torch.uint8,device='cuda')
    start=torch.empty(len(data),dtype=torch.long,device='cuda')
    with ThreadPoolExecutor(2)as pool:
        pending={j:pool.submit(gather,r)for j,r in enumerate(items[:3])}
        for j in range(len(items)):
            x=pending.pop(j).result()
            if j+3<len(items):pending[j+3]=pool.submit(gather,items[j+3])
            a,b=stops[j:j+2]; data[a:b].copy_(x);start[a:b]=a
    print('loaded',part,len(items),len(data),data.numel()//2**20,round(time.monotonic()-t,2))
    return data.permute(0,3,1,2),start,[key(x)for x in items]

def randomize(rgb,strength):
    n=len(rgb)
    rand=lambda:torch.rand(n,1,1,1,device=rgb.device)
    # Random subpixel phases and blur mixtures mimic the loss of high frequencies,
    # without translating any edge target in the supervision.
    x=rgb
    a=rand()
    def size(z,s):
        return F.interpolate(F.avg_pool2d(z,s,s),z.shape[-2:],mode='bilinear',align_corners=False)
    soft=.71*pool(x,3)+.29*pool(x,5)
    block=size(x,2)
    rough=size(x,3)
    mat=soft+rand()*(block-soft)
    mat=mat+a**2*(rough-mat)
    grid=torch.rand(n,1,6,6,device=x.device)
    mod=F.interpolate(grid,x.shape[-2:],mode='bilinear',align_corners=False)
    u=((.26+.84*rand())*(.54+.86*mod)*strength).clamp(0,1)
    y=x+(mat-x)*u
    grey=y.mean(1,True)
    y=y+.55*rand()*(pool(y-grey,5)-(y-grey))
    noise=torch.randn_like(x)*.013+F.interpolate(torch.randn(n,3,16,16,device=x.device),x.shape[-2:],mode='bilinear')*.021
    band=(pool(y,3)-pool(y,9))
    y=y+.19*(rand()-.5)*band+rand()*noise
    return y.clamp(0,1)

def pair(data,ix,train=True,scale=1.):
    ds,start,_=data
    begin=start[ix]
    prior=torch.maximum(ix[:,None]-ix.new_tensor([1,2,4])[None],begin[:,None])
    # No current-frame reference in the loss. All slots refer to strictly earlier images.
    actual=ds[ix].float()/255.
    gt,gen,m=actual.split((3,3,1),1)
    first=ds[begin,:3].float()/255.
    hist=ds[prior].float()/255.
    rgb,emitted=hist[:,:,:3],hist[:,:,3:6]
    # Prior views are degraded and occluded. The first frame stays immutable.
    rough=randomize(rgb.flatten(0,1),.9).unflatten(0,(len(ix),3))
    choose=lambda:torch.rand(len(ix),1,1,1,device=ix.device)
    rough=torch.where((choose()<.37)[:,None],emitted,rough)
    x=randomize(gt,scale)
    if train:
        # Random dropouts support matched controls.
        mask=choose()
        first=torch.where(mask<.09,x,first)
        rough=torch.where((mask>.88)[:,None],x[:,None],rough)
    refs=torch.cat((first[:,None],rough),1)
    return x,refs,gt,m

def delta(z):
    xx=F.pad(z,(1,1,1,1),mode='replicate')
    return torch.cat((xx[:,:,1:-1,2:]-xx[:,:,1:-1,:-2],xx[:,:,2:,1:-1]-xx[:,:,:-2,1:-1]),1)
def band(z):
    y=z.mean(1,True)
    return torch.cat([y-pool(y,k) for k in (3,5,9)],1)
def objective(y,target,m,tag):
    inner=F.max_pool2d(m,7,1,3)
    w=.025+.45*m+1.05*inner
    def avg(v):return (v.abs().mean(1,True)*w).sum()/w.sum().clamp_min(1.)
    pred=band(y);ref=band(target)
    l1=avg(y-target)
    texture=avg(pred-ref)
    contrast=avg(pool(pred.abs(),5)-pool(ref.abs(),5))
    weak=avg((1.02*ref.abs()-pred.abs()).relu())
    edge=avg(delta(y)-delta(target))
    if tag=='camera':return 22*l1+13*texture+7*edge+13*contrast+6*weak
    elif tag=='etched':return 18*l1+9*texture+4*edge+27*contrast+26*weak
    raise KeyError(tag)

@torch.no_grad()
def validate(model,dataset,probe):
    samples=dataset[1]
    selection=torch.arange(0,len(samples),5,device='cuda')
    selection=selection[selection>samples[selection]]
    observed=[]
    for ix in selection.split(16):
        x,h,y,w=pair(dataset,ix,False)
        with torch.autocast('cuda',torch.bfloat16):
            q=model(x,h)
            f=model(x,torch.cat((h[:,:1],x[:,None].expand(-1,3,-1,-1,-1)),1))
        def score(v):
            a,b=map(band,(v,y))
            seq=[(v-y).abs(),(a-b).abs(),(pool(a.abs(),5)-pool(b.abs(),5)).abs(),a.abs(),b.abs()]
            return torch.stack([(a.mean(1,True)*w).sum() for a in seq]+[w.sum()])
        observed.append(torch.stack([score(k)for k in (x,f,q)]))
        if probe:break
    v=torch.stack(observed).sum(0)
    return (255*v[:,:-1]/v[:,-1:].clamp_min(1.)).cpu().numpy()
def train():
    tag,mode=sys.argv[1:3]
    probe=mode=='probe'
    assert tag in ('etched','camera')
    torch.set_num_threads(1)
    torch.manual_seed(751)
    fit=load('fit')
    dev=load('dev')
    assert not (set(fit[2])&set(dev[2]))
    now=time.monotonic()
    candidate=TexturePrior().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(candidate).eval().requires_grad_(False)
    pars=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float32]
    raw,copy=map(pars,(candidate,ema))
    opt=torch.optim.AdamW(candidate.parameters(),.00024,weight_decay=.002,fused=True)
    destination=home/('prior_'+tag+('_probe'if probe else ''))
    count=2700
    history=dict(train=fit[2],dev=dev[2],code=sha(P(__file__)),model=sha(P('memory_prior.py')),checks=[],kind=tag)
    best=1.e9
    for i in range(1,(12 if probe else count)+1):
        ix=torch.randint(len(fit[1]),(16,),device='cuda')
        ix=torch.maximum(ix,fit[1][ix]+1)
        x,h,y,w=pair(fit,ix)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00031*min(1.,i/130)*(.1+.9*.5*(1+math.cos(i*math.pi/count)))
        with torch.autocast('cuda',torch.bfloat16):out=candidate(x,h)
        loss=objective(out,y,w,tag)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.7,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(copy,raw,max(.013,2./(i+2)))
        if i in (100,count)or i%450==0 or probe and i==12:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(763)
                check=validate(ema,dev,probe)
            assert np.isfinite(check).all()
            cr=check[2]
            score=float(cr[0]+cr[1]+1.1*cr[2]+.83*abs(cr[3]-cr[4]))
            history['checks'].append(dict(step=i,loss=float(loss),metrics=check.tolist(),score=score))
            print('progress',i,round(time.monotonic()-now,2),float(loss),check.round(3),flush=True)
            if score<best:
                best=score
                tmp=destination.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=i),tmp)
                tmp.replace(destination.with_suffix('.pt'))
                history['selected']=i
            destination.with_suffix('.json').write_text(json.dumps(history))
    print('peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':train()
