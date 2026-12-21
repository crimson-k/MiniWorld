"""Causal latent memory. The real trajectory appears in this file strictly as a training or scoring target."""
from latent_memory import *
from rgb_io import length,rows,key,sha
import json,numpy as np,math,time,sys
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor as Pool
P=Path
work=P(os.environ['mem'])
cache=P(os.environ['mc'])
S=P(os.environ['scene'])

def dataset(part,stage,reader,dry,sub='native'):
    assert part in ('fit','dev')
    paths=cache/('native_train_C'+stage) if part=='fit' else S/('native_dev_'+stage)/'raw'
    cases=sorted(rows(part),key=length,reverse=True)
    if sub=='native':
        cases=[r for r in cases if (paths/(key(r)+'.npz')).exists()]
    if dry:cases=cases[:3]
    elif sub=='native':assert len(cases)==(96 if part=='fit'else 48)
    assert cases
    offsets=np.cumsum([0]+[(length(r)+3)//4 for r in cases])
    n=int(offsets[-1])
    xf=torch.empty((n,48,15,20),device='cuda',dtype=torch.float16)
    target=torch.empty_like(xf)
    vis=torch.empty(n,1,15,20,device='cuda')
    start=torch.empty(n,device='cuda',dtype=torch.long)
    def get(r):
        name=key(r)
        target=np.load(cache/'gt'/(name+'.npy'),allow_pickle=False)
        if sub=='native':
            with np.load(paths/(name+'.npz'),allow_pickle=False)as v:
                z=v['latent'][0].transpose(1,0,2,3).copy()
            assert abs((target[0].astype('f')-z[0]).mean())<.002
        else:
            z=np.load(cache/'C'/(name+'.npy'),allow_pickle=False)
            z[:1]=target[:1]
        with np.load(S/'gt'/(name+'.npz'),allow_pickle=False)as f:mask=f['x'][...,7].copy()
        return [torch.from_numpy(t) for t in (z,target,mask)]
    with Pool(2)as pool:
        tasks={j:pool.submit(get,r)for j,r in enumerate(cases[:3])}
        for i,r in enumerate(cases):
            z,y,m=tasks.pop(i).result()
            if i+3<len(cases):tasks[i+3]=pool.submit(get,cases[i+3])
            lo,hi=offsets[i:i+2]
            xf[lo:hi].copy_(z)
            target[lo:hi].copy_(y)
            vis[lo:hi]=F.avg_pool2d(m.cuda()[:,None].float()/255.,16)
            start[lo:hi]=int(lo)
    assert torch.isfinite(xf).all() and torch.isfinite(target).all()
    pm,conf=screen(reader,xf,start)
    table=reference_table(xf,conf,start)
    ids=torch.arange(n,device=xf.device)
    ids=ids[start!=ids]
    print('set',part,stage,sub,len(cases),n,'error',float((xf.float()-target).square().mean().sqrt()))
    return xf,target,vis,pm,table,ids,[key(r)for r in cases]

def draw(data,i,aug):
    x,y,m,p,ref,_,_=data
    t=i
    j=ref[i]
    source=x[t].float()
    h=x[j].float()
    if aug:
        r=torch.rand(len(i),1,1,1,device=i.device)
        source=source+torch.randn_like(source)*.025*(r>.68)
    return (source,h,p[j]),y[t].float(),m[t]

def criterion(delta,mask,x,gt,region,balance):
    region=F.max_pool2d(region,3,1,1)
    w=1+balance*region
    y=delta+x
    def error(v):return (v.mean(1,True)*w).mean()/w.mean()
    dc=(gt-y)
    mse=error(dc.square())
    edge=error((dc-F.avg_pool2d(dc,3,1,1,count_include_pad=False)).abs())
    l1=error((dc.square()+.00025).sqrt())
    seg=F.binary_cross_entropy_with_logits(mask,region,pos_weight=mask.new_tensor(4.))
    return 5*mse+2.5*l1+.86*edge+.047*seg

@torch.inference_mode()
def validate(ema,dev,mode='all'):
    seen=[]
    for ids in dev[5][::2].split(64):
        args,y,m=draw(dev,ids,False)
        with torch.autocast('cuda',torch.bfloat16):delta,mask=ema(*args,mode)
        d0=(args[0]-y).square().mean(1,True)
        d=(args[0]+delta-y).square().mean(1,True)
        m=F.max_pool2d(m,3,1,1)
        seen.append(torch.stack([d.sum(),d0.sum(),(d*m).sum(),(d0*m).sum(),delta.square().sum()/48]))
    a,b,c,e,v=torch.stack(seen).sum(0)
    return [round(f,6)for f in torch.stack((1-a/b,1-c/e,v/b)).tolist()]

def main():
    name,phase,count=sys.argv[1:4]
    assert name in ('visible','whole','encoded')
    torch.manual_seed(724)
    torch.set_num_threads(1)
    t=time.time()
    reader=new_reader()
    probe=phase=='probe'
    sub='encoded'if name=='encoded'else 'native'
    train=dataset('fit','4000',reader,probe,sub)
    dev=dataset('dev','4000',reader,probe)
    assert not set(train[-1])&set(dev[-1])
    print('ready',time.time()-t)
    net=MemoryDecoder().to(device='cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.00042,fused=True,weight_decay=.01)
    state=lambda m:list(m.parameters())+[t for t in m.buffers()if t.dtype==torch.float]
    orig,other=state(net),state(ema)
    prefix=work/('native_'+name+('_probe' if probe else ''))
    curve=[]
    steps=int(count)
    best=-1e4
    for i in range(1,(8 if probe else steps)+1):
        opt.zero_grad(set_to_none=True)
        ids=train[5][torch.randint(len(train[5]),(48,),device='cuda')]
        args,target,m=draw(train,ids,True)
        opt.param_groups[0]['lr']=.00048*min(1,i/120)*(.13+.87*(1+math.cos(math.pi*i/steps))/2)
        with torch.autocast('cuda',torch.bfloat16):out=net(*args)
        loss=criterion(*out,args[0],target,m,12 if name=='visible'else 2.5)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(other,orig,max(.014,2/(i+2)))
        if i%320==0 or i in (120,steps) or probe and i==8:
            z=validate(ema,dev)
            score=z[0]+z[1]*(1.25 if name=='visible'else .6)
            assert torch.isfinite(loss) and torch.isfinite(norm) and np.isfinite(score)
            print(i,round(time.time()-t,1),round(loss.item(),6),z)
            curve.append(dict(i=i,seconds=time.time()-t,loss=loss.item(),fractions=z))
            if score>best:
                best=score
                torch.save(dict(net=ema.state_dict(),dev=z,step=i,version='surface_latent_read_v1',source=sub),prefix.with_suffix('.writing'))
                prefix.with_suffix('.writing').replace(prefix.with_suffix('.pt'))
            prefix.with_suffix('.json').write_text(json.dumps(dict(loss=curve,trained=train[-1],dev=dev[-1]),indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
