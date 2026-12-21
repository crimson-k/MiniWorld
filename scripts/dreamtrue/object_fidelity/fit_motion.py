"""Fit causal memory on MiniWorld rollouts from paired training episodes.
Train labels are used by the loss only. Development rollouts select the checkpoint.
"""
from pathlib import Path as P
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json,math,sys,time,os,torch,numpy as np
from torch.nn import functional as F
from rgb_io import rows,key,length,robot,read_video,D,sha
from motion_memory import ShortMemory,down
from train_rgb import loss,diff_loss,roughness,gray,grow
p=P(os.environ['mem'])
mc=P(os.environ['mc'])
scene=P(os.environ['scene'])

def native(part,step):
    if part=='fit':return mc/('native_train_C'+step)
    if part=='dev' and step=='4000':return scene/'native_dev_4000'/'raw'
    if part=='dev' and step=='3000':return mc/'native_dev_C3000'
    if part=='test':return scene/('guideFinal'+step)/'raw'
    raise ValueError(part)

def pack(part,step,probe):
    assert part in ('fit','dev')
    root=native(part,step)
    cases=[r for r in rows(part) if (root/(key(r)+'.npz')).is_file()]
    assert cases and all(r['split']=='train'for r in cases)
    if probe:cases=sorted(cases,key=length,reverse=True)[:3]
    else:assert len(cases)==(96 if part=='fit'else 48),len(cases)
    starts=np.cumsum([0]+[(length(r)+3)//4 for r in cases])
    n=int(starts[-1])
    frames=torch.empty((n,240,320,14),device='cuda',dtype=torch.uint8)
    start=torch.empty(n,device='cuda',dtype=torch.long)
    def load(r):
        ids=np.arange(0,length(r),4)
        with np.load(root/(key(r)+'.npz'),allow_pickle=False)as h:
            b=h['bgr']
        assert len(b)==length(r)
        now,near=b[ids],b[np.maximum(ids-1,0)]
        arm=robot(r,ids)
        gt=read_video(D/r['video'],ids)
        with np.load(scene/'gt'/(key(r)+'.npz'),allow_pickle=False)as f:m=f['x'][...,7:8].copy()
        return np.concatenate((now,arm,near,gt,m),axis=-1)
    with ThreadPoolExecutor(2)as tp:
        work={i:tp.submit(load,r)for i,r in enumerate(cases[:3])}
        for i,r in enumerate(cases):
            x=work.pop(i).result()
            if i+3<len(cases):work[i+3]=tp.submit(load,cases[i+3])
            a,b=starts[i:i+2]
            frames[a:b].copy_(torch.from_numpy(x))
            start[a:b]=int(a)
    t=torch.arange(n,device=start.device)
    print(part,step,len(cases),n)
    return frames,start,t[t!=start],[key(r) for r in cases]

def sample(ds,i,jitter=False):
    frames,start=ds[:2]
    x,arm,last,y,m=frames[i].permute(0,3,1,2).float().div_(255).split((3,4,3,3,1),1)
    first=frames[start[i],:,:,10:13].permute(0,3,1,2).float()/255
    prev=torch.maximum(i[:,None]-i.new_tensor([[1,4]]),start[i,None])
    past=frames[prev,:,:,:3].permute(0,1,4,2,3).float()/255
    history=torch.cat((last[:,None],past),1)
    assert first.shape==x.shape
    if jitter:
        # A randomly blurred generated frame makes reliance on preceding observations useful.
        w=torch.rand(len(i),1,1,1,device=x.device)
        x=torch.where(w<.09,.82*down(x,3)+.18*x,x)
        x=x+torch.randn_like(x)*(.007*(w>.77))
    labels=torch.stack((i,start[i],*prev.unbind(1)),1)
    aux=F.avg_pool2d(frames[labels,:,:,13].float()/255,8)
    return (x,first,arm,history),y,m,aux

def yuv(y):
    # First-order model of the native RGB24 -> YUV420 -> BGR path applied to every variant.
    base=gray(y)
    return base+F.interpolate(F.avg_pool2d(y-base,2),scale_factor=2,mode='nearest')-1./255.

def penalty(rec,sg,seen,gt,m,multi,arm,detail):
    yc=yuv(rec)
    basic=loss(rec-1./255.,sg,gt,m,arm[:,3:4])
    edge=diff_loss(yc,gt,m+.035)
    full=(yc-gt).square().mean((1,2,3)).add(3e-5).log().mean()
    q=.15*full+basic+2.25*edge
    if seen is not None:
        q=q+.064*F.binary_cross_entropy_with_logits(seen[:,[0,1,3,4]].float(),multi,pos_weight=m.new_tensor(10.))
    # Enforce sharper local relief even where a 1-2 pixel displacement is ambiguous.
    band=grow(m,7)+grow(-m,7)
    wt=m+.3*band
    r,g=roughness(yc),roughness(gt)
    def quality(z):return F.avg_pool2d(z.abs()*wt,8,4)
    comp=F.avg_pool2d(wt,8,4)
    target=quality(g)*1.075
    relation=(F.relu(target-quality(r))+.32*F.relu(quality(r)-target)).sum()/comp.sum().clamp_min(1)
    return q+(9.5 if detail else 2.4)*relation

@torch.inference_mode()
def validate(model,ds,probe=False,option='all'):
    def psnr(a,b,reg=None):
        d=(a-b).square().mean(1,True)
        if reg is None:v=d.mean((1,2,3))
        else:
            den=reg.sum((1,2,3))
            v=torch.where(den>128,(d*reg).sum((1,2,3))/den,torch.nan)
        return -10*v.clamp_min(1e-10).log10()
    measures=[]
    for i in ds[2][::4].split(16):
        args,y,m,_=sample(ds,i)
        with torch.autocast('cuda',torch.bfloat16):rec=model(*args,option)[0]
        img=yuv(rec.clamp(0,1))
        avg=lambda v:(v.abs()*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
        r,g=roughness(img),roughness(y)
        measures.append(torch.stack((psnr(img,y),psnr(img,y,grow(m,9)),avg(r),avg(g),avg(r-g)),1))
        if probe:break
    return torch.cat(measures).nanmean(0).cpu().numpy()

def train():
    mode,phase,total,split=sys.argv[1:5]
    steps=int(total)
    probe=phase=='probe'
    assert mode in ('short','patch','detail')
    torch.manual_seed(784);torch.set_num_threads(1)
    model=ShortMemory(mode).to('cuda',memory_format=torch.channels_last)
    ck=p/'read_field.pt'
    model.channel.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['net'])
    shadow=deepcopy(model).requires_grad_(False).eval()
    params=[{'params':model.channel.parameters()}]
    if model.read is not None:params.append({'params':model.read.parameters()})
    optim=torch.optim.AdamW(params,lr=8.e-5,weight_decay=.002,fused=True)
    allstate=lambda m:list(m.parameters())+[v for v in m.buffers() if v.dtype==torch.float]
    u,v=allstate(model),allstate(shadow)
    root=p/('motion_'+mode+'_'+split+('_probe'if probe else ''))
    tt=['4000','3000'] if 'both' in split else ['4000']
    fit=[pack('fit',s,probe)for s in tt]
    dev=[pack('dev',s,probe)for s in tt]
    assert not set(fit[0][-1])&set(dev[0][-1])
    if len(fit)>1 and not probe:assert set(fit[0][-1])==set(fit[1][-1])
    report=dict(trained=fit[0][-1],dev=dev[0][-1],version='native_patch_v1',base=sha(ck),seed=784,memory=[-1,-4,-16],curve=[])
    best=-1.e6; t=time.monotonic()
    for i in range(1,(4 if probe else steps)+1):
        batch=fit[i%len(fit)]
        ids=batch[2][torch.randint(len(batch[2]),(16,),device='cuda')]
        args,y,m,wm=sample(batch,ids,True)
        lr=min(1,i/110)*(.15+.85*(1+math.cos(math.pi*i/steps))/2)
        optim.param_groups[0]['lr']=lr*5.4e-5
        if len(params)>1:optim.param_groups[1]['lr']=lr*.00029
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            out=model(*args)
            err=penalty(*out,y,m,wm,args[2],mode=='detail')
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.6,error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():torch._foreach_lerp_(v,u,max(.011,2/(i+2)))
        if i in (140,steps) or i%420==0 or probe and i==4:
            z=np.stack([validate(shadow,d,probe)for d in dev])
            overall=z[:,0]+.54*z[:,1]-2.2*np.abs(z[:,2]/z[:,3]-1.04)-34*z[:,4]
            rank=float(overall.mean()+.35*overall.min())
            print(i,z.round(5),round(time.monotonic()-t,1),round(err.item(),4))
            report['curve'].append(dict(step=i,metrics=z.tolist(),score=rank,time=time.monotonic()-t))
            if rank>best:
                best=rank
                report['best_step']=i
                temp=root.with_suffix('.writing')
                torch.save(dict(net=shadow.state_dict(),version='native_patch_v1',mode=mode,step=i),temp)
                temp.replace(root.with_suffix('.pt'))
            root.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':train()
