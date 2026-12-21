"""Learn when estimated contact is a reliable source of motion. No rollout teacher forcing."""
from trust_arm_view import *
from fit_camera_measurement import measurements
from fit_texel_canonical import cache,root
from pose_correspondences import center
from prepare_surface_labels import key,train_examples
from render_training_volumes import path
import time,numpy as np,math,sys,copy
from torch.nn import functional as F
def prepare(probe):
    tag='followPhoto_2100'
    with np.load(path(tag,False,2))as f:
        keys=list(f['keys']);idx=f['index']; p=f['pose']
    assert set(keys)==set(map(key,train_examples()))
    prior=[];arms=[];err=[];num=[];q=keys[:8 if probe else 432]
    for i,k in enumerate(q):
        with np.load(cache/'capture_texel_fit'/(k+'.npz'))as v: pose=v['pose']
        with np.load(cache/'colour_orientation_softPhotos'/(k+'.npz'))as v:
            err.extend([v['error']]*len(pose));arms.append(v['arm'])
        assert len(pose)==len(arms[-1])==np.sum(idx==i)
        prior.append(pose);num.append(len(pose))
    N=sum(num)
    dev='cuda'
    tensor=lambda x:torch.as_tensor(np.asarray(x),device=dev,dtype=torch.float)
    pose=tensor(p[:N])
    prior=center(tensor(np.concatenate(prior)),pose[:,3:6])
    quality=torch.stack([pose[:,16],tensor(err)],1)
    labels=measurements((N,q));index=torch.as_tensor(idx[:N],device=dev,dtype=torch.long)
    durations=torch.as_tensor(num,device=dev,dtype=torch.long)
    offsets=durations.cumsum(0)-durations
    rot=labels[:,3:].view(N,3,3);ref=rot[offsets[index]]
    dR=rot@ref.transpose(-1,-2)
    start=labels[offsets[index],:3]
    point=labels[:,:3]+(dR@(pose[:,3:6]-start).unsqueeze(-1)).squeeze(-1)
    targets=raw([point,start,dR.flatten(1)])
    return prior,pose[:,:16],tensor(np.concatenate(arms)),quality,targets,durations,offsets,q
def draw(ds,batch,T):
    src,photo,hand,u,gt,d,start,_=ds
    rows=torch.randint(len(start),(batch,),device='cuda')
    times=(torch.rand(batch,device='cuda')*(d[rows]-T+1).clamp_min(1.)).long()+start[rows]
    i=times[:,None]+torch.arange(T,device='cuda')
    ok=i<start[rows,None]+d[rows,None]
    i=i.clamp_max(len(src)-1)
    p=src[i];g=photo[i]
    scale=(.2+2.*torch.rand(batch,1,1,device='cuda').square())
    # Training-set visual measurements are optimistic. Add both persistent and local errors.
    delta=torch.randn(batch,1,6,device='cuda')+.35*torch.randn(batch,T,6,device='cuda')
    delta=delta*scale*delta.new_tensor([1.05,1.05,.28,.036,.036,.036])
    g=fix(g.flatten(0,1),delta.flatten(0,1)).reshape_as(g)
    return (p,g,hand[i],u[i]),gt[i],ok
def loss(net,inp,y,mask):
    p,q,a,b=net(*inp)
    dp=(xy(p[...,:3])-xy(y[...,:3])).norm(dim=-1)
    d=(p[...,:3]-y[...,:3]).norm(dim=-1)*1000.
    r=(p[...,6:15]-y[...,6:15]).norm(dim=-1)*40.51
    conf=(q-(raw([dp[...,None],r[...,None]])+.22).detach().log()).abs().mean(-1)
    dif=pose9(p)-pose9(y)
    dyn=(dif-prev(dif,1)).norm(dim=-1)
    error=(dp+.22).log()+.3*(d+1.).log()+1.15*(r+.46).log()+.21*(dyn+.5).log()+.10*conf
    value=(error*mask).sum()/mask.sum()
    return value,[dp.median(),r.median(),dyn.median(),a[...,0].mean(),b[...,0].mean(),a[...,3:].sum(-1).mean()]
def train(tag,steps,batch,probe):
    torch.manual_seed(722);torch.set_num_threads(1)
    ds=prepare(probe)
    model=Fusion().cuda();ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),.00062,fused=True,weight_decay=.002)
    t=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00062*min(1.,i/140)*(.55+.45*math.cos(i/steps*math.pi))
        inp,y,keep=draw(ds,batch,40)
        opt.zero_grad(set_to_none=True)
        total,log=loss(model,inp,y,keep)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.017,2./(i+2)))
        if i in (1,10,steps)or i%300==0:print(i,round(float(total.detach()),4),[round(float(q.detach()),4)for q in log],round((time.monotonic()-t)/i,4),torch.cuda.max_memory_reserved()//1048576)
        if (i==steps//2 and not probe)or i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(model=ema.state_dict(),motion='followPhoto_2100',keys=list(map(str,ds[-1]))),f)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

