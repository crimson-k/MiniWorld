"""Single-pass two-axis causal readout in 32 response directions per block.
Source features are from unmodified B. The auxiliary caption-free regressor sees
no future images and no observed arm pose. Projected differences remain targets,
never inputs. Train/validation splits separate whole paired source trajectories.
"""
from probe_b_causal_xy import *
import math
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.seq=nn.Sequential(nn.GroupNorm(8,d),nn.SiLU(),nn.Conv2d(d,d,3,padding=1),nn.SiLU(),nn.Conv2d(d,d,1))
    def forward(self,x):return x+self.seq(x)
class Response(nn.Module):
    def __init__(self,d=96,mode='state'):
        super().__init__()
        self.mode=mode
        n={'state':1153,'arm':2,'both':1154}[mode]
        self.pre=nn.Linear(n,d)
        self.body=nn.Sequential(Residual(d),Residual(d),nn.SiLU(),nn.Conv2d(d,64,1))
    def forward(self,h,a,t):
        time_code=(t.float().reshape(-1,1,1)*2-1).expand(-1,300,-1)
        items=[time_code]
        if self.mode!='arm':
            x=h.float()
            items.append((x-x.mean(1,keepdim=True))/12.)
        if self.mode!='state':items.append(a.float()[:,:,None]*4)
        x=self.pre(torch.cat(items,2)).transpose(1,2).reshape(-1,self.pre.out_features,15,20)
        return self.body(x).flatten(2).transpose(1,2).float()*32.

def load(ids):
    rows=[r for r in sets['fit'] if r['episode_index'] in ids]
    assert len(rows)==len(ids)
    groups=set(r['pair'] for r in rows)
    full=[]
    for r in rows:
        x=torch.load(TMP/('xy'+str(args.layer))/(key(r)+'.pt'),weights_only=True,mmap=True,map_location='cpu')
        assert x['key']==key(r)
        full.append([x[n].cuda() for n in ('h','d','w','a','t')])
    return [torch.cat(xs) for xs in zip(*full)],groups
def audit(net,ds):
    h,d,w,a,t=ds
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        z=torch.cat([net(h[i:i+16],a[i:i+16],t[i:i+16]) for i in range(0,len(t),16)]).float()
    def summary(x,y):
        keep=w*(1-a*6).clamp_min(0)
        def weighted(v):return float((v.mean(-1)*keep).sum()/keep.sum())
        base=weighted(y.square())
        return dict(cos=round(weighted(x*y)/(weighted(x.square())*base)**.5,4),fraction=round(1-weighted((x-y).square())/base,4),norm=round((weighted(x.square())/base)**.5,4))
    def direction(x):return x
    return dict(horizontal=summary(z[:,:,:32],d[:,:,:32].float()),vertical=summary(z[:,:,32:],d[:,:,32:].float()),signed=summary(z,d.float()))
def train(args):
    torch.manual_seed(1120)
    train,source=load(args.fit);valid,held=load(args.valid)
    assert not(source & held)
    net=Response(mode=args.mode).cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.005,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=.0001)
    print('SIZE',len(train[-1]),len(valid[-1]),len(source),len(held),sum(p.numel() for p in net.parameters()))
    tic=time.perf_counter()
    best=-float('inf');best_state=None
    for i in range(1,args.steps+1):
        idx=torch.randint(len(train[-1]),(args.batch,),device='cuda')
        h,d,w,a,t=[r[idx] for r in train]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=net(h,a,t)
        # Cover the visible object and immediate surroundings. A small fraction
        # of background examples discourages feature spillover into the robot.
        wt=(w*30+.025)*(1-5*a).clamp_min(.025)
        err=(z-d.float())/32
        loss=(err.square().mean(-1)*wt).sum()/wt.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sch.step()
        if i==1 or i%args.interval==0 or i==args.steps:
            stat=audit(net,valid)
            charge=round(time.perf_counter()-tic,2)
            print('MOTION',args.mode,i,round(float(loss),5),stat,charge,torch.cuda.max_memory_reserved()//1048576)
            if stat['signed']['fraction']>best:
                best=stat['signed']['fraction']
                best_state=dict(layer=args.layer,step=i,mode=args.mode,fit=args.fit,valid=args.valid,stat=stat,
                    weights={k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    target=OUT/'xy'/(args.tag+'.pt')
    assert not target.exists() and best_state is not None
    torch.save(best_state,target)
    print('BEST',args.tag,best_state['step'],best_state['stat'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--layer',type=int,choices=[18,24],required=True)
    p.add_argument('--fit',type=int,nargs='+',required=True)
    p.add_argument('--valid',type=int,nargs='+',required=True)
    p.add_argument('--mode',choices=['arm','state','both'],default='state')
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--interval',type=int,default=200)
    p.add_argument('--batch',type=int,default=24)
    args=p.parse_args();train(args)
