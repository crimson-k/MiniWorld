"""Supervise render-to-video correspondences and orientation on the fitting trajectories only."""
from pose_correspondences import *
from fit_forecast_registration import loadset,cache,root,measurements,relative,loss as pose_loss
import math,sys,time,copy,numpy as np
def observations(ds,tag):
    codes=[];xyz=[];B=[];score=[];motion=[]
    for name in ds[-1]:
        with np.load(cache/('colour_orientation_'+tag)/(name+'.npz'))as item:
            codes.append(int(item['idx']));xyz.append(item['translation']);B.append(item['base'])
            score.append(float(item['error']));motion.append(item['arm'])
    assert sum(map(len,motion))==ds[-2]
    tensor=lambda a:torch.as_tensor(np.asarray(a),device='cuda',dtype=torch.float)
    return tensor(codes).long(),tensor(xyz),tensor(B),tensor(score),tensor(np.concatenate(motion))
def draw(ds,cal,n):
    patch,corner,_,_,prior,*rest=ds
    route,loc,basis,error,arm=cal
    i=torch.randint(ds[-2],(n,),device='cuda')
    g=ds[-3][i]
    source=prior[i]
    trust=(.53-error[g])[:,None].clamp(0.,.23)/.23
    q=source[:,3:6]*(1.-trust)+loc[g]*trust
    p=center(source,q)
    noise=torch.randn_like(p[:,:6])*p.new_tensor([2.4,2.4,.62,.075,.075,.075])
    noise*=torch.rand_like(p[:,:1])**1.4*1.5
    p=fix(p,noise)
    first=(route[g],basis[g],error[g])
    return i,patch[i].permute(0,3,1,2).float()/255.,p,corner[i],first,arm[i]
def supervise(steps,labels,ids):
    total,log=pose_loss([(p,c)for p,c,_ in steps],labels,ids)
    pos,rot,seed=[v[ids]for v in labels]
    for p,c,(uv,local,flow,alpha,logits)in steps:
        with torch.no_grad():
            y=pos[:,None]+(local+(p[:,None,3:6]-seed[:,None]))@rot.transpose(1,2)
            goal=uvmap(y)-uv
            w=alpha*torch.where(goal.norm(dim=2)>16.,.2,1.)
        err=(flow-goal).norm(dim=2)
        scale=(err.detach()+.7).reciprocal()
        conf=F.smooth_l1_loss(logits.sigmoid(),scale.clamp(.04,.96),beta=.15,reduction='none')
        term=((torch.log(.4+err)+.6*conf)*w).sum()/w.sum().clamp_min(1.)
        total=total+.72*term
        log.append(term)
    return total,log
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(90929);torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    tagvol='softPhotos'
    vol=VisualPrior(tagvol)
    model=PoseFit(mode).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    params=lambda m:list(m.parameters())+[a for a in m.buffers()if a.dtype==torch.float]
    left,right=params(ema),params(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.00028,fused=True,weight_decay=.005)
    ds=loadset(probe);codes=observations(ds,tagvol)
    labels=relative(measurements(ds),ds[-3],ds[-2])
    t=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00028*min(1.,i/175)*(.56+.44*math.cos(i/steps*math.pi))
        opt.zero_grad(set_to_none=True)
        ids,images,p,origin,first,arm=draw(ds,codes,batch)
        with torch.autocast('cuda',torch.bfloat16):
            seq=apply(model,vol,images,p,origin,first,arm,2)
        value,parts=supervise(seq,labels,ids)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%250==0:
            print(i,round(float(value.detach()),4),[round(float(e.detach()),4)for e in parts],round((time.monotonic()-t)/i,4),torch.cuda.max_memory_reserved()//1048576)
        if (i==steps//2 and not probe)or i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as out:
                torch.save(dict(weight=ema.state_dict(),keys=ds[-1],volume=tagvol,rounds=2,kind=mode),out)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

