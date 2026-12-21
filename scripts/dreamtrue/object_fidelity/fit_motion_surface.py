"""Fit contrastive image and transition critics using actual MiniWorld outputs.
Only training RGBs enter the critic positive class; the inference model accepts
the query crop and three causal memory slots only.
"""
import json,time,os,math,sys
import numpy as np
from pathlib import Path as P
from copy import deepcopy
from paired_crops import training_crops
from motion_surface import torch,nn,F,pool,grey,MotionSurface,FrequencyCritic
from rgb_io import sha

home=P(os.environ['mem'])

def data(split):
    z,start,ids=training_crops(split)
    with torch.no_grad():
        allowed=torch.arange(len(z),device='cuda')
        allowed=allowed[allowed>start+1]
        sizes=[]
        for q in allowed.split(128):
            # The crop also moves with the target, so attend to silhouette and RGB changes.
            a=z[q,:6].float()/255.
            b=z[q-1,:6].float()/255.
            mask=a[:,3:4]
            moving=(mask*(a-b).abs().mean(1,True)).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(50.)
            hidden=(1.-mask.sum((1,2,3))/a[:,4].sum((1,2)).clamp_min(80.)).clamp(0,1)
            sizes.append(.24+moving.clamp_max(.14)*11.+hidden*.42)
    return z,start,ids,allowed,torch.cat(sizes)

def sample(d,ix,flip=False):
    z,start,_,_,_=d
    q=torch.cat((ix,ix-1))
    first=start[q]
    indices=torch.stack((first,q-1,(q-6).clamp_min(first)),1)
    v=z[q].float()/255.
    slots=z[indices].float()/255.
    memory=torch.cat((slots[:,:,6:9],slots[:,:,3:4]),2)
    if flip:
        f=(torch.rand(len(ix),1,1,1,device='cuda')>.5).repeat(2,1,1,1)
        v=torch.where(f,v.flip(-1),v);memory=torch.where(f[:,None],memory.flip(-1),memory)
    return v[:,:9],memory,v[:,9:12],v[:,12:13]

def measures(output,now,target,visible):
    proxy,flow,pattern,color=output
    base=now[:,6:9]
    w=(visible+.06)*(.07+now[:,3:4])
    def avg(q):return (q.abs().mean(1,True)*w).sum()/w.sum().clamp_min(1.)
    gt=grey(target)
    current=grey(proxy)
    before=grey(base)
    high=lambda x:x-pool(x,5)
    # Supervise low frequencies strongly. When the GT RGB is in a different
    # position, prefer a plausible edge with restrained displacement over a ghost.
    bias=(proxy-base)
    match=torch.exp(-pool((base-target).abs().mean(1,True),9)*10.)
    c=avg((proxy-target)*match)
    fine=avg((high(current)-high(gt))*match)
    body=avg(pool(bias,7))
    calm=avg(bias)
    style=avg(pool(high(current).abs()-high(gt).abs(),7))
    tv=avg((flow-pool(flow,3)))
    bound=avg(flow)
    obj=6.*c+6.*fine+3.*style+6.5*body+1.7*calm+.09*tv+.035*bound
    metric=torch.stack([avg(before-gt),avg(current-gt),avg(high(before)-high(gt)),avg(high(current)-high(gt)),
                        avg(high(before)),avg(high(current)),avg(high(gt)),avg(bias),bound])
    return obj,metric

def masks(pred,gt):
    # Weights belong to the training objective; they never enter generator inputs.
    shared=(pred*gt).sqrt()
    w=.025+F.avg_pool2d(shared,8)
    a,b=w.chunk(2)
    return w,.5*(a+b)

def critic_value(scores,weights,mode):
    def norm(score,w):
        if mode=='real':score=F.relu(1.-score)
        elif mode=='fake':score=F.relu(1.+score)
        else:score=-score
        return (score*w).sum()/w.sum()
    return norm(scores[0],weights[0])+.7*norm(scores[1],weights[1])

@torch.inference_mode()
def quality(net,d,probe):
    stats=[]
    for ix in d[3][::11].split(10):
        x,h,y,w=sample(d,ix)
        with torch.autocast('cuda',torch.bfloat16):pred=net(x,h)
        _,r=measures(pred,x,y,w)
        stats.append(r)
        if probe:break
    return torch.stack(stats).mean(0).cpu().numpy()

def run():
    torch.set_num_threads(1)
    torch.manual_seed(832)
    probe=sys.argv[1]=='probe'
    train,dev=data('fit'),data('dev')
    assert not set(train[2])&set(dev[2])
    net=MotionSurface().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    critic=FrequencyCritic().to('cuda',memory_format=torch.channels_last)
    weights=lambda m:list(m.parameters())+[t for k,t in m.named_buffers()if k.endswith(('running_mean','running_var'))]
    a,b=map(weights,(net,ema))
    gen=torch.optim.AdamW(net.parameters(),.00016,betas=(.78,.97),weight_decay=.002,fused=True)
    opt=torch.optim.Adam(critic.parameters(),.000095,betas=(.1,.94),fused=True)
    total=4200
    prefix=home/('motion_surface'+('_probe'if probe else ''))
    log=dict(train=train[2],dev=dev[2],code=sha(P(__file__)),net=sha(P('motion_surface.py')),history=[])
    t=time.monotonic();best=1.e9
    for step in range(1,(12 if probe else total)+1):
        j=torch.multinomial(train[4],10,replacement=True)
        x,h,y,g=sample(train,train[3][j],True)
        w=masks(x[:,3:4],g)
        lr=.00021*min(1.,step/90)*(.24+.76*(.5+.5*math.cos(math.pi*step/total)))
        gen.param_groups[0]['lr']=lr
        gen.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):p=net(x,h)
        current=p[0].clamp(0,1)
        critic.train().requires_grad_(True)
        with torch.autocast('cuda',torch.bfloat16):
            s=critic(y)
            r=critic(current.detach())
        d=critic_value(s,w,'real')+critic_value(r,w,'fake')
        d.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        critic.eval().requires_grad_(False)
        with torch.autocast('cuda',torch.bfloat16):f=critic(current)
        adv=critic_value(f,w,'push')
        loss,stats=measures(p,x,y,g)
        # The spatial and temporal critics primarily guide texture, not low-frequency color.
        final=loss+.125*min(1.,step/240 if not probe else 1.)*adv
        final.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.45,error_if_nonfinite=True);gen.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.012,2./(step+2)))
        if step in (180,1050,2250,3300,total)or step%600==0 or probe and step==12:
            values=quality(ema,dev,probe)
            print('step',step,round(time.monotonic()-t,2),'loss D G',np.around([float(z.detach())for z in (loss,d,adv)],4),'dev',np.around(values,5),flush=True)
            log['history'].append([step,values.tolist()])
            score=values[1]+.6*values[3]+1.4*abs(values[6]-values[5])
            if step>=600 and score<best or probe or step==total:
                if step!=total or score<best:best=score;log['selected']=step
                path=prefix if step==log['selected']else home/'motion_surface_late'
                temp=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=step),temp)
                temp.replace(path.with_suffix('.pt'))
            if step==total:
                late=deepcopy(log);late['selected']=step
                (home/'motion_surface_late.json').write_text(json.dumps(late))
            prefix.with_suffix('.json').write_text(json.dumps(log))
    print('peak MiB',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':run()
