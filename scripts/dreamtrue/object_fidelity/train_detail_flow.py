"""Fit a residual probability flow on raw generated training crops.
The target is a corresponding sharp surface involving labels only in the objective.
"""
from pathlib import Path as P
from copy import deepcopy
import torch,numpy as np
import time,os,math,json,sys
from torch.nn import functional as F
from paired_crops import training_crops
from motion_labels import teacher_model,match
from detail_flow import context,SIGMA,draw,ResidualFlow,VolumeMemory,pool
from rgb_io import sha

p=P(os.environ['mem'])
@torch.no_grad()
def precompute(net,teacher,name,probe):
    x,start,ids=training_crops(name)
    select=torch.arange(len(x),device='cuda')
    select=select[select>start]
    if probe:select=select[:192]
    records=torch.empty((len(select),16,128,128),dtype=torch.uint8,device='cuda')
    stats=[];t=time.monotonic()
    for j,q in enumerate(select.split(14)):
        active=x[q].float()/255.
        refs=torch.maximum(q[:,None]-q.new_tensor([1,7])[None],start[q,None])
        a=x[start[q],6:9].float()/255.
        h=x[refs][:,:,6:9].float()/255.
        assert torch.all(refs<q[:,None])
        observed=context(net,active[:,:9],a,h)
        frame,paint,c,seen,cover,vis=observed
        target,w,best,gap=match(teacher,frame,seen,active[:,9:12],active[:,12:13])
        y=torch.cat((*observed,target,w),1)
        records[j*14:j*14+len(q)].copy_(y.clamp(0,1).mul(255).round().byte())
        stats.append(torch.cat((gap,best[:,None],w.mean((2,3))),1))
    metrics=torch.cat(stats).mean(0)
    print('prepared',name,len(records),metrics.tolist(),round(time.monotonic()-t,2),flush=True)
    return records,ids
def value(ds,i):
    x=ds[i].float()/255.
    return x[:,:12].split((3,3,3,1,1,1),1),x[:,12:15],x[:,15:16]
def high(u):
    y=u.mean(1,True)
    return torch.cat([y-pool(y,k) for k in (3,5,9)],1)
def energy(u):
    return torch.cat((pool(u.abs(),5),pool(u.abs(),11)),1)
def target_resolution(frame,y):
    delta=y-frame
    return ((delta-.76*pool(delta,7))/SIGMA).clamp(-4,4)
def source_loss(model,ds,i):
    obs,y,w=value(ds,i)
    frame=obs[0]
    desired=target_resolution(frame,y)
    t=torch.rand(len(frame),1,1,1,device=i.device)*.995
    noise=torch.randn_like(frame)
    noisy=noise*(1-t)+desired*t
    with torch.autocast('cuda',torch.bfloat16):v=model(obs,noisy,t)
    delta=(noisy+(1.-t)*v)
    result=(frame+delta*SIGMA).clamp(0,1)
    def avg(q,wt=w):return (q.mean(1,True)*wt).sum()/wt.sum().clamp_min(1.)
    base=(v-desired+noise).square()
    flow=avg(base,w+.018)
    a,b=high(result),high(y)
    edge=avg((a-b).abs())
    pressure=avg((energy(a)-energy(b)).abs())
    insufficient=avg((energy(b)*1.02-energy(a)).relu())
    return flow+2.6*edge+5.3*pressure+5.4*insufficient

@torch.no_grad()
def validation(net,ds,probe):
    buf=[]
    for i in torch.arange(0,len(ds),10,device='cuda').split(12):
        observed,y,w=value(ds,i)
        f=draw(net,observed,4)
        start=observed[0]
        def report(z):
            a,b=high(z),high(y)
            return torch.stack([(v.mean(1,True)*w).sum()for v in [(z-y).abs(),(a-b).abs(),(energy(a)-energy(b)).abs(),a.abs(),b.abs()]]+[w.sum()])
        buf.append(torch.stack((report(start),report(f))))
        if probe:break
    stat=torch.stack(buf).sum(0)
    return (255.*stat[:,:-1]/stat[:,-1:]).cpu().numpy()
def main():
    mode=sys.argv[1];assert mode in ('run','probe')
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(919)
    frozen=VolumeMemory().to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    frozen.load_state_dict(torch.load(p/'feature_vol.pt',weights_only=True,map_location='cpu')['net'])
    teacher=teacher_model(p/'visual_lookup.pt')
    ds,names=precompute(frozen,teacher,'fit',probe)
    dev,check=precompute(frozen,teacher,'dev',probe)
    assert not (set(names)&set(check))
    net=ResidualFlow().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    tensors=lambda m:list(m.parameters())+[t for n,t in m.named_buffers()if n.endswith(('running_mean','running_var'))]
    a,b=map(tensors,(net,ema))
    optimizer=torch.optim.AdamW(net.parameters(),.00022,weight_decay=.0008,fused=True)
    log=dict(train=names,dev=check,code=sha(P(__file__)),hashes={s:sha(P(s))for s in ('paired_crops.py','motion_labels.py','detail_flow.py','appearance_residual.py')},history=[])
    path=p/('conditional_flow'+('_probe' if probe else ''))
    total=3400;best=1.e10;t=time.monotonic()
    for count in range(1,(12 if probe else total)+1):
        i=torch.randint(len(ds),(18,),device='cuda')
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00024*min(1.,count/94)*(.1+.90*(.5+.5*math.cos(math.pi*count/total)))
        loss=source_loss(net,ds,i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.65,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.015,2/(count+2)))
        if count in (150,total)or count%620==0 or probe and count==12:
            r=validation(ema,dev,probe)
            print('step',count,round(time.monotonic()-t,2),'loss',round(float(loss.detach()),4),'dev',r.round(4),flush=True)
            log['history'].append(dict(step=count,metrics=r.tolist()))
            z=r[1];score=float(.42*z[0]+.50*z[1]+1.1*z[2]+.36*abs(z[3]-z[4]))
            if score<best:
                best=score;log['selected']=count
                name=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=count),name)
                name.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(log))
    print('peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
