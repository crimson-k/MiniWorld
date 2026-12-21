"""Supervised memory training on precise phase-aligned Wan reconstructions, fit split only.
Simulated masks are loss weights only. The generated-crop origins are fixed before labels load.
"""
import os,sys,time,json,math
from pathlib import Path as P
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.nn import functional as F
import numpy as np
from phase_memory import PacketReader,pool
from visual_memory_codes import detail
from rgb_io import key,length,sha,rows
home=P(os.environ['mem'])
mc=P(os.environ['mc'])
target=P(os.environ['scene'])/'gt'
samples=mc/'four_frame_training_input'

def selected():
    scope=[(part,r)for part in ['fit','dev'] for r in rows(part)if part=='dev' or
          (mc/'native_train_C4000'/(key(r)+'.npz')).exists()]
    pairs=set()
    for p,count in [('fit',4),('dev',1)]:
        for task in sorted({r['task']for _,r in scope}):
            pool=sorted({r['pair']for part,r in scope if part==p and r['task']==task})
            pairs.update(pool[:count])
    chosen=[(part,r)for part,r in scope if r['pair']in pairs]
    assert len(chosen)==60 and not(pairs&{r['pair']for r in rows('test')})
    return chosen

def load(split):
    seq=[r for part,r in selected() if part==split]
    assert len(seq)==(48 if split=='fit'else 12)
    seq.sort(key=length,reverse=True)
    acc=np.cumsum([0]+[(length(r)+3)//4 for r in seq])
    def get(r):
        name=key(r)
        with np.load(mc/(split+'_C4000_s'+('4' if split=='fit' else '1'))/(name+'.npz')) as f:
            b=f['rect'][1::1 if split=='fit'else 4].astype('i')
        history=np.load(samples/(name+'.npy'))
        with np.load(target/(name+'.npz'))as f:source=f['x']
        assert len(b)==len(history)==len(source)
        yy,xx=np.mgrid[0:128,0:128]
        y=source[np.arange(len(b))[:,None,None],b[:,1,None,None]+yy,b[:,0,None,None]+xx]
        return history,np.concatenate([y[...,:3],y[...,7:8]],3)
    packet=torch.empty((int(acc[-1]),4,128,128,3),device='cuda',dtype=torch.uint8)
    gt=torch.empty((len(packet),128,128,4),device='cuda',dtype=torch.uint8)
    begin=torch.empty(len(gt),device='cuda',dtype=torch.long)
    t=time.monotonic()
    with ThreadPoolExecutor(2)as ex:
        pending={j:ex.submit(get,r)for j,r in enumerate(seq[:3])}
        for j in range(len(seq)):
            a,b=acc[j:j+2]
            p,y=pending.pop(j).result()
            if j+3<len(seq):pending[j+3]=ex.submit(get,seq[j+3])
            packet[a:b].copy_(torch.from_numpy(p))
            gt[a:b].copy_(torch.from_numpy(y))
            begin[a:b]=int(a)
    print('loaded',split,len(seq),len(gt),round(time.monotonic()-t,2))
    return packet.permute(0,1,4,2,3),gt.permute(0,3,1,2),begin,[key(r)for r in seq]

def sample(ds,idx,train=True):
    decoded,target,start,_=ds
    b=len(idx)
    # Never read future subframes. The only true RGB observation is the first view.
    start=start[idx]
    j=(idx[:,None]-idx.new_tensor([[1,5]])).clamp_min(start[:,None])
    occ=decoded[idx].float()/255.
    labels=target[idx].float()/255.
    old=decoded[j,-1].float()/255.
    first=target[start,:3].float()/255.
    if train:
        interp=lambda y:F.interpolate(y,(128,128),mode='bilinear',align_corners=False)
        rand=lambda *s:torch.rand(b,*s,device=idx.device)
        # Some noise and local corruption cope with forecast-specific uncertainty.
        d=occ.flatten(1,2)
        blur=(pool(d,3)-d)*interp(rand(1,7,7))*.41
        corr=interp(torch.randn(b,12,12,12,device=idx.device))*.006
        d=(d+(blur+corr)*(rand(1,1,1)<.24)).clamp(0,1)
        occ=d.unflatten(1,(4,3))
        old=torch.where((rand(1,1,1,1)<.1),first[:,None],old)
    refs=torch.cat((first[:,None],old),1)
    if train:
        # Use exact pixels, no interpolation on the RGB reconstruction labels.
        y=idx.new_tensor([1,-1])[torch.randint(0,2,(b,),device=idx.device)]
        z=(y==1)[:,None,None,None,None]
        occ=torch.where(z,occ,occ.flip(-1))
        labels=torch.where(z[:,0],labels,labels.flip(-1))
        refs=torch.where(z,refs,refs.flip(-1))
    return occ,refs,(labels[:,:3],labels[:,3:4],occ[:,-1])

def objective(result,labels,report=False):
    out,high,alpha,trust=result
    y,vis,prev=labels
    w=.038+.74*F.max_pool2d(vis,7,1,3)+.65*vis
    def avg(q):return (w*q.abs().mean(1,True)).sum()/w.sum().clamp_min(1.)
    ydet=detail(y);new=detail(out);orig=detail(prev)
    detail_err=avg(new-ydet)
    contrast=avg(pool(ydet.abs(),5)-pool(new.abs(),5))
    high_err=avg(high-((y-prev)-pool(y-prev,5)))
    rgb=avg(y-out)
    color=avg(pool(out-y,7))
    edge=avg(new.abs()-ydet.abs())
    goal=16.*rgb+5.*color+12.*detail_err+5.*high_err+6.*contrast+4.*edge
    b=alpha.sigmoid()
    seg=1.-(2*(b*vis).sum()+2)/((b+vis).sum()+2)+F.binary_cross_entropy_with_logits(alpha,vis)
    win=(pool((out.detach()-y).abs().mean(1,True),5)<pool((prev-y).abs().mean(1,True),5)).float()
    useful=avg(F.binary_cross_entropy_with_logits(trust,win,reduction='none'))
    obj=goal+.19*seg+.042*useful
    if report:
        return torch.stack([obj,avg(prev-y)*255.,rgb*255.,avg(orig-ydet)*255.,detail_err*255.,avg(orig)*255.,avg(new)*255.,avg(ydet)*255.,seg])
    return obj

@torch.no_grad()
def verify(net,dev,probe):
    use=torch.where(torch.arange(len(dev[2]),device='cuda')>dev[2])[0][::3]
    values=[]
    for slots in use.split(16):
        x,refs,truth=sample(dev,slots,False)
        with torch.autocast('cuda',torch.bfloat16):z=net(x,refs)
        values.append(objective(z,truth,True))
        if probe:break
    return torch.stack(values).mean(0).cpu().numpy()

def train():
    mode=sys.argv[1]
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(771)
    fit,dev=map(load,['fit','dev'])
    assert not(set(fit[3])&set(dev[3]))
    net=PacketReader().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    tensors=lambda m:list(m.parameters())+[t for n,t in m.named_buffers()if t.dtype==torch.float32 and n.endswith(('running_mean','running_var'))]
    a,b=map(tensors,(net,ema))
    optimizer=torch.optim.AdamW(net.parameters(),.00018,weight_decay=.0015,fused=True)
    log=dict(train=fit[3],dev=dev[3],code=sha(P(__file__)),net=sha(P('phase_memory.py')),history=[])
    path=home/('phase_memory'+('_probe' if probe else ''))
    total=5350;best=1.e10;t=time.monotonic()
    for count in range(1,(14 if probe else total)+1):
        i=torch.randint(len(fit[2]),(16,),device='cuda')
        i=torch.maximum(i,fit[2][i]+1)
        now,refs,labels=sample(fit,i)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00028*min(1.,count/145)*(.10+.90*(.5+.5*math.cos(math.pi*count/total)))
        with torch.autocast('cuda',torch.bfloat16):p=net(now,refs)
        loss=objective(p,labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.9,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.012,2/(count+2)))
        if count in (140,total)or count%500==0 or probe and count==14:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(532)
                r=verify(ema,dev,probe)
            print('step',count,round(time.monotonic()-t,2),'loss',round(float(loss.detach()),4),'dev',r.round(4),flush=True)
            log['history'].append(dict(step=count,score=r.tolist()))
            if r[0]<best:
                best=float(r[0]);log['selected']=count
                name=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=count),name)
                name.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(log))
    print('peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':train()
