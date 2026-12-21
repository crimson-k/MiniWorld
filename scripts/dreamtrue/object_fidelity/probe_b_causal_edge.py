"""Regress B's own visible mask at 4px resolution from the block-24 stream.
For training only, decode unedited B and use the existing visible-surface reader
as a teacher. Frame 0 and joints for the arm come from allowed conditioning.
No decoded/generated future clip or future state is needed during intervention.
"""
from probe_b_causal_response import *
class EdgeSupport(nn.Module):
    def __init__(self,d=96):
        super().__init__()
        self.pre=nn.Linear(1154,d)
        self.body=nn.Sequential(Residual(d),Residual(d),Residual(d),nn.SiLU(),nn.Conv2d(d,d,1),nn.SiLU(),nn.Conv2d(d,16,1),nn.PixelShuffle(4))
    def forward(self,h,a,t):
        x=h.float()
        f=(x-x.mean(1,keepdim=True))/12.
        t=(t.float().reshape(-1,1,1)*2-1).expand(-1,300,-1)
        x=self.pre(torch.cat((t,a[:,:,None]*4,f),2))
        return self.body(x.transpose(1,2).reshape(-1,96,15,20)).flatten(2)[:,0].float()

def sample(r):
    name=key(r);source=TMP/'delta24'/(name+'.pt')
    assert r in sets['fit']
    frame=torch.load(source,weights_only=True,map_location='cpu',mmap=True)
    a,t=frame['a'],frame['t']
    tv,ct=torch.unique(t,return_counts=True)
    n=length(r)
    assert len(tv)==4 and (ct==(n-1)//4).all()
    # Each active token occurs once for each sampled noise level in increasing
    # absolute latent time. Check the FK maps for every frame before pairing.
    idx=sum((t==v).long().cumsum(0)*(t==v) for v in tv)
    def aggregate(u):
        p=F.avg_pool2d(u[:,None],16,16)[:,0]
        return p[1:].reshape(-1,4,300).mean(1)
    expect=aggregate(torch.from_numpy((robot(r,range(n))[...,3]>0).astype('f')))
    torch.testing.assert_close(expect[idx-1],a)
    with np.load(OUT/'base'/(name+'.npz')) as b:
        assert str(b['code'])==frame['code'],name
        p=torch.tensor(b['m'][:,0],dtype=torch.float32)/255.
        v=F.avg_pool2d(p[:,None],4,4)
        support=v[1:].reshape(-1,4,4800).mean(1)
    return [frame['h'],a,t,support[idx-1]]
def subset(ids):
    data=[r for r in sets['fit'] if r['episode_index'] in ids]
    assert len(data)==len(ids)
    pieces=[]
    for r in data:
        pieces.append([q.cuda()for q in sample(r)])
    return [torch.cat(xs)for xs in zip(*pieces)],{r['pair']for r in data}
@torch.no_grad()
def report(model,ds):
    h,a,t,y=ds
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=torch.cat([model(h[i:i+20],a[i:i+20],t[i:i+20])for i in range(0,len(h),20)]).sigmoid()
    def score(idx):
        # Same FK occlusion policy as the single-pass intervention.
        v=F.interpolate(a[idx].view(-1,1,15,20),scale_factor=4,mode="nearest").view(-1,4800)<1/6
        s=(z[idx]>=.50)&v
        gt=(y[idx]>=.50)&v
        intersection=(s & gt).float().sum()
        return list(round(float(q),4) for q in
            (intersection/(s|gt).float().sum().clamp_min(1),
             intersection/s.sum().clamp_min(1),intersection/gt.sum().clamp_min(1)))
    return score(t>0),[score(t==k)[0]for k in torch.unique(t)]
def run(args):
    torch.manual_seed(3219)
    tr,tra=subset(args.fit);va,val=subset(args.valid)
    assert not (tra&val)
    model=EdgeSupport().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.005,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=.0001)
    best=-1
    tic=time.perf_counter()
    for i in range(1,args.steps+1):
        idx=torch.randint(len(tr[-1]),(args.batch,),device='cuda')
        h,a,t,y=[x[idx] for x in tr]
        with torch.autocast('cuda',dtype=torch.bfloat16):log=model(h,a,t)
        p=log.sigmoid()
        bce=F.binary_cross_entropy_with_logits(log,y)
        dice=1-(2*(p*y).sum(1)+1)/(p.sum(1)+y.sum(1)+1)
        loss=bce+.20*dice.mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step();sch.step()
        if i in (1,args.steps) or i%200==0:
            score,level=report(model,va)
            print('EDGE SUPPORT',i,score,level,float(loss),round(time.perf_counter()-tic,1),torch.cuda.max_memory_reserved()//1048576)
            if score[0]>best:
                best=score[0];state=dict(step=i,fit=args.fit,valid=args.valid,score=score,levels=level,
                model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    dest=OUT/'delta24'/(args.tag+'.pt')
    assert not dest.exists();torch.save(state,dest)
    print('BEST',state['step'],state['score'],state['levels'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    p.add_argument('--fit',type=int,nargs='+',required=True)
    p.add_argument('--valid',type=int,nargs='+',required=True)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--batch',type=int,default=24)
    run(p.parse_args())

