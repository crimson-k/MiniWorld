"""Fit causal transport dynamics using supervised poses on the 432 fitting videos.
No measured pose is reinserted into the stream, including inside sampled subsequences.
"""
from grip_observer import *
from collect_response_trace import name
from rgb_io import rows,key,length
from surface_patches import root
import time,numpy as np,sys,copy
from concurrent.futures import ThreadPoolExecutor
from motion_partitions import split,learning
FOLD=int(sys.argv[6])
def prepare(probe):
    pool=sorted(rows('fit'),key=length,reverse=True)
    assert len(pool)==432
    work=[r for r in pool if split(r)!=FOLD and (name(probe)/(key(r)+'.npz')).is_file()]
    assert len(work)>=2
    if not probe:assert set(map(key,work))==set(map(key,learning(FOLD)))
    n=sum(map(length,pool))
    alloc=lambda *s:torch.empty(*s,device='cuda')
    pic=torch.empty(n,43,43,17,dtype=torch.uint8,device='cuda')
    p=alloc(n,16);t=alloc(n,6,3,4);loc=alloc(n,2)
    r0=alloc(len(pool),128,128,5)
    target=alloc(n,12)
    traces=[]
    def read(r):
        with np.load(name(probe)/(key(r)+'.npz'))as z:
            return tuple(z[k]for k in ('view','pose','tf','origin','first','target'))
    start=time.monotonic();b=0
    with ThreadPoolExecutor(3)as tp:
        active=[tp.submit(read,r)for r in work[:4]]
        for i,r in enumerate(work):
            view,pos,tf,origin,ref,y=active.pop(0).result()
            if i+4<len(work):active.append(tp.submit(read,work[i+4]))
            n0=length(r)
            k=slice(b,b+n0)
            for dest,v in zip((pic[k],p[k],t[k],loc[k],r0[i],target[k]),(view,pos,tf,origin,ref,y)):
                dest.copy_(torch.from_numpy(v))
            traces.append([b,n0]);b+=n0
    print('loaded',len(work),b,round(time.monotonic()-start,2))
    return (pic,p,t,loc,r0.div_(255.)),target,torch.tensor(traces,device='cuda'),[key(r)for r in work]
def sample(batch,span,ds):
    source,y,idx,names=ds
    pic,p,t,origin,ref=source
    sel=torch.randint(len(idx),(batch,),device='cuda')
    start,n=idx[sel].T
    k=(torch.rand(batch,device='cuda')*(n-span+1).clamp_min(0)).long()
    k=(torch.rand_like(k.float())>.23).long()*k
    u=k[:,None]+torch.arange(span,device='cuda')
    j=start[:,None]+torch.minimum(u,n[:,None]-1)
    images=pic[j].float()/255.
    poses=p[j].clone()
    # Uncertainty in the absolute forecast should not spoil the motion target.
    offset=.00165*torch.randn(batch,1,3,device='cuda')
    poses[...,:3]+=offset
    return (images,poses,t[j],origin[j],ref[sel],k==0),y[j],y[start,:3],u<n[:,None]
def angle(r):
    return r.flatten(-2).norm(dim=-1)*.70710678
def discrepancy(v,a,R,r):
    field=(project(v)-project(a)).norm(dim=-1)
    depth=(v[...,2]-a[...,2]).abs()*180.
    angular=angle(R-r)
    return torch.log1p(field*1.5)+.53*torch.log1p(depth)+.66*torch.log1p(angular*28.)
def objective(model,batch):
    args,y,o,valid=batch
    with torch.autocast('cuda',torch.bfloat16):pred,st=model(*args)
    P,R,Q,uncertain=pred
    D,k,logits,retention,body,rot,A,d=st
    com=y[...,:3];lab=y[...,3:].unflatten(-1,(3,3))
    old=prev(com)
    rottrue=lab@prev(lab).transpose(-1,-2)
    # Supervision under all rigid hypotheses is computed in metres.
    residual=(A@old[:,:,None,:,None]).squeeze(-1)+d-com[:,:,None]
    label=residual.norm(dim=-1)+.033*angle(A-rottrue[:,:,None])
    prior=(-torch.log1p(label*2400.)*3.).softmax(-1)
    moving=((com-old).norm(dim=-1)+.033*angle(rottrue-model.I))>.0009
    w=valid.float()*(.42+1.7*moving.float()+.44*((com-o[:,None]).norm(dim=-1)>.018))
    w[:,0]=0.
    avg=lambda z:(z*w).sum()/w.sum().clamp_min(1.)
    base=((Q[:,0]-o).norm(dim=-1)*500.).log1p().mean()
    # Supervise a material point anchored to the estimated initial observation.
    mark=com+(lab@(Q.detach()-o[:,None]).unsqueeze(-1)).squeeze(-1)
    motion=avg(discrepancy(P,mark,R,lab))
    anchor=avg(discrepancy(body,mark,rot,lab))
    update=(D@prev(mark)[...,None]).squeeze(-1)+k-mark
    vel=avg((update.norm(dim=-1)*2800.).log1p()+.66*(angle(rottrue-D)*96.).log1p())
    ce=avg(-(prior*logits.log_softmax(-1)).sum(-1))
    # Summarize trajectory reliability without observing physical contact at deployment.
    dist=(project(P)-project(mark)).norm(dim=-1)
    turn=angle(R-lab)
    tag=torch.stack([dist<2.,turn<.087266],2).float()
    confidence=avg(F.binary_cross_entropy_with_logits(uncertain,tag,reduction='none').mean(-1))
    slip=(P-prev(P))-(mark-prev(mark))
    agreement=avg((slip.norm(dim=-1)*830.).log1p()+.57*(angle((R-prev(R))-(lab-prev(lab)))*62.).log1p())
    total=motion+.31*anchor+.19*base+.45*vel+.18*ce+.16*confidence+.54*agreement
    return total,[motion,anchor,vel,ce,agreement,avg((dist<2.).float()),avg((turn<.0873).float()),avg(retention[:,:,0])]
def run(tag,mode,steps,batch,span,probe):
    torch.set_num_threads(1);torch.manual_seed(71615)
    torch.set_float32_matmul_precision('highest')
    model=MovementObserver(mode).cuda()
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),.00036,weight_decay=.002,fused=True)
    ds=prepare(probe);t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+5)/100.)*(.555+.445*math.cos(math.pi*i/(steps*2)))
        opt.param_groups[0]['lr']=.00046*scale
        opt.zero_grad(set_to_none=True)
        loss,items=objective(model,sample(batch,span,ds))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(avg.parameters()),list(model.parameters()),max(.017,2./(i+2.)))
        if i in (1,10,steps)or i%500==0:
            print('step',i,'objective',round(float(loss.detach()),4),[round(float(z.detach()),4)for z in items],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode=mode,fold=FOLD,model=avg.state_dict(),keys=ds[-1],step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]),'--probe'in sys.argv)

