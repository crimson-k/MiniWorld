"""Train in-episode registration and selective transfer on generated images from the fit split.
Targets identify high-quality memory correspondences only for losses; no annotation enters forward.
"""
from pathlib import Path
from copy import deepcopy
from learn_surfaces import get_data,split,home,sha,rows,key
from fine_memory import FineMemory
from reproject_motion import align_target
from remember_patches import *
import sys,time,math,json,numpy as np

def frozen():
    path=home/'reproject_edge.pt'
    model=FineMemory().to('cuda',memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['net'])
    return model.requires_grad_(False).eval()

@torch.no_grad()
def target_patch(model,past,goal,valid):
    def vector(rgb):
        def yy(z):return z-blur(z,5)
        return torch.cat((fold(rgb),fold(yy(grey(rgb)))*1.92),-1)
    n=len(goal)
    target=vector(goal).float()
    observed=vector(past.flatten(0,1)[:,:3]).view(n,4096,-1).float()
    quality,distance=model.affinity_prior(past)
    # Search the whole observed surface for a true high-resolution target-patch match.
    # The teacher never sees the eval trajectory or any rendering of the object.
    d=target.square().sum(2,True)+observed.square().sum(2)[:,None]
    d=d.baddbmm(target,observed.transpose(1,2),beta=1,alpha=-2).clamp_min(0.)
    logref=quality+.71*distance-d*2.1
    weight,choice=logref.topk(5,2)
    chosen=d.gather(2,choice[:,:,:1]).squeeze(2)
    gate=pool(valid)
    return choice,weight.softmax(2),chosen,gate

def losses(x,y,mask,body,past,o,teacher):
    out,sim,ix,gate=o
    chosen,p,d,valid=teacher
    def mean(q,w):return (q*w).sum()/w.sum().clamp_min(1.)
    pred=sim.log_softmax(2).gather(2,chosen)
    fit=(.2+.8*torch.exp(-d/1.42))*valid
    lookup=-mean((pred*p).sum(2),fit)
    curr_dist=fold(body-y).square().sum(2)
    accept=torch.sigmoid((curr_dist*1.28-d-.14)*4.1)
    gatepen=mean(F.binary_cross_entropy_with_logits(pool(gate),accept,reduction='none'),valid)
    hit=mean((ix==chosen[:,:,:1]).any(2).float(),fit)
    vis=x[:,3:4]*mask
    def high(a):return a-blur(a,5)
    def diff(a,b):return mean((a-b).abs().mean(1,True),vis)
    rgb=diff(out,y)
    t=grey(y);g=grey(out)
    hf=diff(high(t),high(g))
    def amplitude(v):return torch.cat((blur(v.abs(),9),blur(v.abs(),5),F.max_pool2d(v.abs(),3,1,1)),1)
    power=diff(amplitude(high(g)),amplitude(high(t)))
    preserve=diff(blur(out,5),blur(body,5))
    keep=mean((out-body).abs().mean(1,True),1-x[:,3:4])
    return 21*rgb+12*hf+21*power+5*preserve+10*keep+.22*lookup+.093*gatepen,hit

@torch.no_grad()
def evaluate(module,base,ds,probe):
    scores=[]
    for ix in torch.arange(0,len(ds),8,device='cuda').split(8):
        x,h,y,m=split(ds,ix)
        with torch.autocast('cuda',torch.bfloat16):
            anchor=base(x,h)[0]
            out=module(x,h,anchor)[0]
        gt,mask,_=align_target(x,y,m)
        v=x[:,3:4]*mask
        def measure(z):
            a,b=grey(z),grey(gt)
            q=a-blur(a,5);u=b-blur(b,5)
            measures=[(z-gt).abs().mean(1,True),(q-u).abs(),(blur(q.abs(),7)-blur(u.abs(),7)).abs(),q.abs(),u.abs()]
            return torch.stack([(w*v).sum() for w in measures]+[v.sum()])
        scores.append(torch.stack((measure(out),measure(anchor))))
        if probe:break
    z=torch.stack(scores).sum(0)
    return (255*z[:,:-1]/z[:,-1:].clamp_min(1)).cpu().numpy()
def train():
    phase=sys.argv[1]
    probe=phase=='probe';torch.manual_seed(871);torch.set_num_threads(1)
    fit,dev=[get_data(part,probe)for part in ('fit','dev')]
    base=frozen()
    net=ReadAppearance().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    params=list(net.parameters())
    observed=lambda model: list(model.parameters())+[b for b in model.buffers()if b.dtype==torch.float32 and b.ndim==1]
    track,shadow=observed(net),observed(ema)
    opt=torch.optim.AdamW(params,lr=.00027,weight_decay=.0006,fused=True)
    n=3200
    when=time.monotonic();best=1e8
    report=dict(encoder=sha(home/'reproject_edge.pt'),fit=[key(r)for r in rows('fit')],dev=[key(r) for r in rows('dev')],steps=n,log=[])
    path=home/('look_marks_probe' if probe else 'look_marks')
    for i in range(1,(5 if probe else n)+1):
        x,h,y,m=split(fit,torch.randint(len(fit),(8,),device='cuda'))
        # Randomly hide older views so the same reader can serve as a single-anchor control.
        u=torch.rand(len(x),1,1,1,1,device='cuda')
        h[:,1:]*=(u>.12);h[:,:1]*=(u<.87)
        a,b,delta=align_target(x,y,m)
        teacher=target_patch(net,h,a,b*x[:,3:4])
        with torch.autocast('cuda',torch.bfloat16):
            body=base(x,h)[0]
            out=net(x,h,body)
        loss,acc=losses(x,a,b,body,h,out,teacher)
        opt.param_groups[0]['lr']=.00028*min(1.,i/90)*(.15+.85*.5*(1+math.cos(math.pi*i/n)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.7,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(shadow,track,max(.019,2./(i+2)))
        if i in (150,n)or i%640==0 or probe and i==5:
            assert any(u.abs().max()>.00001 for k,u in ema.named_buffers() if k.endswith('running_mean'))
            vals=evaluate(ema,base,dev,probe)
            val=vals[0]
            score=float(val[0]+1.35*val[1]+1.7*val[2]+.8*abs(val[3]-val[4]))
            print(i,round(time.monotonic()-when,2),round(float(loss.item()),4),round(float(acc.item()),3),vals.round(4),flush=True)
            report['log'].append(dict(step=i,score=score,data=vals.tolist()))
            if score<best:
                best=score;report['selected']=i
                tmp=path.with_suffix('.write')
                torch.save(dict(net=ema.state_dict(),step=i,version='cross_surface_k5_v2'),tmp)
                tmp.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':train()
