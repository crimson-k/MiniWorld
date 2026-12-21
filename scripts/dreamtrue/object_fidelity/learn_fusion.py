"""Supervise each frequency band only on the training split. No labels influence patch extraction."""
from carry_surface import datasets,pathof,p
from surface_fusion import SurfaceFusion,torch,nn,F,grey,blur,morph
from reproject_motion import align_target
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as P
from rgb_io import D,length,read_video,key,sha
import numpy as np
import json,math,os,sys,time
def load(split,probe):
    cases=[(part,s,r)for part,s,a,r in datasets()if part==split]
    assert len(cases)==96
    if probe:cases=cases[:2]
    def one(row):
        part,s,r=row
        assert r['split']=='train'
        with np.load(pathof(part,s,r))as a:signal=a['signal'];rect=a['rect']
        with np.load(P(os.environ['scene'])/'gt'/(key(r)+'.npz'))as a:
            labels=a['x']
        y=rect[:,1,None,None]+np.arange(128)[None,:,None]
        x=rect[:,0,None,None]+np.arange(128)[None,None,:]
        patch=labels[np.arange(len(rect))[:,None,None],y,x]
        gt=np.concatenate((patch[...,:3],patch[...,7:8]),-1).transpose(0,3,1,2)
        return torch.from_numpy(np.concatenate((signal[1:],gt[1:]),axis=1))
    starts=np.cumsum([0]+[(length(r)-1)//4 for _,_,r in cases])
    data=torch.empty((int(starts[-1]),36,128,128),dtype=torch.uint8,device='cuda')
    with ThreadPoolExecutor(2)as pool:
        tasks={i:pool.submit(one,c)for i,c in enumerate(cases[:4])}
        for i,r in enumerate(cases):
            a=tasks.pop(i).result()
            if i+4<len(cases):tasks[i+4]=pool.submit(one,cases[i+4])
            data[starts[i]:starts[i+1]].copy_(a)
    print(split,len(data),data.numel()//2**20,flush=True)
    return data
def value(data,i):
    a,b,c=data[i].float().div_(255).split((32,3,1),1)
    return a,b,c
def yuv(q):
    g=grey(q)
    return g+F.interpolate(F.avg_pool2d(q-g,2),scale_factor=2,mode='nearest')-1./255.
def grad(z):
    a=z[:,:,1:,1:]
    return torch.cat(((a-z[:,:,1:,:-1]),(a-z[:,:,:-1,1:])),1)
def bright(z):
    return torch.cat([z-blur(z,k)for k in (3,5,9)],1)
def mavg(t,w):
    return (t.mean(1,True)*w).sum()/w.sum().clamp_min(1.)
def loss(obs,res,y,m,profile):
    mr=obs[:,6:9];seen=obs[:,3:4]
    out,logit,fast,slow=res
    d=yuv(out);raw=yuv(mr)
    ga=grey(d);gb=grey(y)
    cl=bright(ga);gt=bright(gb)
    a,b,delta=align_target(obs,y,m)
    h=bright(grey(a))
    support=seen*b
    wt=morph(m,7)*morph(seen,9)+.19*morph(seen,9)
    error=d-y
    def norm(t,mask):return mavg(t.abs(),mask)
    def stat(q):
        return torch.cat([blur(q.abs(),7),blur(q.abs(),15),morph(q.abs(),5)*.38],1)
    # Score relative to the already-deblurred MR, including errors on the small external ring.
    def reg(z):
        return ((z-y).square().mean(1,True)*wt).sum((1,2,3))+.0017*wt.sum((1,2,3))+1e-3
    rel=(reg(d)/reg(raw)).log().mean()
    rgb=norm(error,wt)
    match=norm(cl-gt,wt)
    detail=norm(cl-h,support)
    coarse=norm(blur(d-a,5),support)
    s,t=stat(cl),stat(h)
    distribution=norm(s-t,support)
    lack=mavg((t*1.04-s).relu(),support)
    ed=norm(grad(ga)-grad(gb),wt[:,:,1:,1:])
    # Distinguish the object boundary from the robot even when one edge is hidden.
    f=grad(ga).square().sum(1,True).add(1e-6).sqrt()
    g=grad(gb).square().sum(1,True).add(1e-6).sqrt()
    ring=(morph(m,9)+morph(-m,9))[:,:,1:,1:]*morph(seen,5)[:,:,1:,1:]
    boundary=norm(morph(f,3)-morph(g,3),ring)
    mask_pen=F.binary_cross_entropy_with_logits(logit,m)
    keep=norm(d-raw,(1-seen)*morph(seen,11))
    base=.68*rel+16*rgb+9*match+6*ed+.12*mask_pen+8*keep+3.2*boundary
    if profile=='stable':return base+2*coarse+6*detail+11*distribution+6*lack
    if profile=='clear':return .72*base+3*coarse+6*detail+23*distribution+19*lack
    raise ValueError(profile)
@torch.inference_mode()
def val(net,dev,probe):
    parts=[]
    for i in torch.arange(0,len(dev),5,device='cuda').split(24):
        z,y,m=value(dev,i)
        with torch.autocast('cuda',torch.bfloat16):out=net(z)[0]
        seen=z[:,3:4]
        a,b,_=align_target(z,y,m)
        def quality(img):
            d=yuv(img)
            wt=morph(m,7)
            g,h,l=map(lambda q:bright(grey(q)),(d,y,a))
            mask=b*seen
            delta=(d-y).square().mean(1,True)
            e=delta.mul(wt).sum((1,2,3))/wt.sum((1,2,3)).clamp_min(1.)
            pix=-10*e.clamp_min(1e-7).log10().mean()
            tex=mavg((g-h).abs(),m)*255
            rgb=mavg((d-y).abs(),m)*255
            m1=mavg((blur(g.abs(),7)-blur(l.abs(),7)).abs(),mask)*255
            c=mavg(g.abs(),mask)/mavg(l.abs(),mask).clamp_min(1e-7)
            return torch.stack((pix,rgb,tex,m1,c))
        parts.append(torch.stack([quality(pred)for pred in (out,z[:,6:9])]))
        if probe:break
    return torch.stack(parts).mean(0).cpu().numpy()
def train():
    profile,mode=sys.argv[1:3]
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(289)
    net=SurfaceFusion().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).requires_grad_(False).eval()
    copy=lambda mod:list(mod.parameters())+[a for a in mod.buffers() if a.dtype==torch.float32]
    x,y1=map(copy,(net,ema))
    opt=torch.optim.AdamW(net.parameters(),.0002,weight_decay=.0015,fused=True)
    train,dev=[load(k,probe) for k in ('fit','dev')]
    path=p/('fusion_'+profile+('_trial' if probe else ''))
    count=3600
    t=time.monotonic();best=-1e9
    report=dict(source=sha(P('surface_fusion.py')),inputs=sha(P('carry_surface.py')),curve=[],profile=profile,steps=count)
    for i in range(1,(6 if probe else count)+1):
        z,y,m=value(train,torch.randint(len(train),(24,),device='cuda'))
        # Occasional write failures. Never fill a missing reference with target pixels.
        rnd=torch.rand(len(z),1,1,1,device='cuda')
        z[:,17:]*=rnd>.08
        z[:,12:17]*=rnd<.95
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.000205*min(1.,i/105)*(.12+.88*(1+math.cos(math.pi*i/count))*.5)
        with torch.autocast('cuda',torch.bfloat16):res=net(z)
        obj=loss(z,res,y,m,profile)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.55,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(y1,x,max(.011,2./(i+2)))
        if i in (160,count) or i%600==0 or probe and i==6:
            assert any(v.abs().max()>.00001 for k,v in ema.named_buffers()if k.endswith('running_mean'))
            values=val(ema,dev,probe)
            r=values[0]
            score=float(r[0]-.40*r[1]-.84*r[2]-1.82*r[3]-(1.6 if profile=='stable'else 4.6)*abs(1.025-r[4]))
            report['curve'].append(dict(step=i,seconds=round(time.monotonic()-t,1),score=score,val=values.tolist()))
            print(i,round(time.monotonic()-t,1),round(obj.item(),4),values.round(4),flush=True)
            if score>best:
                best=score;report['chosen']=i
                tmp=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),profile=profile,step=i),tmp)
                tmp.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()//2**20))
if __name__=='__main__':train()
