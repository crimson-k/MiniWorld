"""Supervise executed joint response at every training command, using measured values as targets only."""
from hand_response import *
from surface_patches import batchval
from prepare_surface_labels import root as cache,nframes,train_examples
from motion_partitions import learning
from concurrent.futures import ThreadPoolExecutor
import time,copy

def training_sample(r):
    q,tr=commands(r);name=key(r)+'.npz';n=len(q)
    with np.load(cache/'patch_fit'/name)as z,np.load(cache/'observation_fit'/name)as o:
        im=z['ref'][0]
        base=o['first']
    with np.load(D/r['reward'])as gt:
        actual=gt['joint_qpos'][:n]
        pose=gt['wrist_pose'][:n]
        touch=gt['gripper_contact_count'][:n,0]
    target=np.concatenate([q[:,:,:6],np.repeat((-.01+.055*q[:,:,6:7]).clip(0.,.04765),2,2)],2)
    obs=actual-target
    # Pose under a labelled joint state is tested only while forming the training targets.
    check,_=tracked(tr,q[:,:,6],obs)
    diff=(check[:,:,6,:,3]-pose[:,:,:3])
    assert np.max(np.abs(diff))<.0008,(key(r),np.abs(diff).max())
    state=np.stack([touch>0,np.abs(obs[:,:,6:]).max(-1)>.005],2)
    return im,base,inputs(q,tr),jac(tr),np.concatenate([obs,state],-1)
def load(fold,probe):
    pool=train_examples()if fold<0 else learning(fold)
    pool=sorted(pool,key=nframes,reverse=True)
    n=max(map(nframes,pool));b=len(pool)
    if probe:pool=pool[:28]
    alloc=lambda *s:torch.zeros(s,device='cuda')
    ref=alloc(b,5,64,64);base=alloc(b,2);data=alloc(b,n,2,19);derivative=alloc(b,n,2,6,2);labels=alloc(b,n,2,10);valid=alloc(b,n,1)
    t=time.monotonic()
    with ThreadPoolExecutor(3)as tp:
        for i,(im,c,x,jacobian,target)in enumerate(tp.map(training_sample,pool)):
            k=len(x)
            ref[i]=F.avg_pool2d(batchval(im[None]),2)[0]
            base[i].copy_(torch.from_numpy(c))
            valid[i,:k]=1.
            for a,z in [(data,x),(derivative,jacobian),(labels,target)]:
                a[i,:k].copy_(torch.from_numpy(z))
                if k<n:a[i,k:]=a[i,k-1:k]
    print('loaded',len(pool),int(valid.sum()),round(time.monotonic()-t,2))
    return ref,base,data,derivative,labels,valid,[key(r)for r in pool]

def loss(out,x,J,y,v):
    q,evt=out
    e=q-y[...,:8]
    proj=(e[...,:6,None]*J).sum(-2).norm(dim=-1)
    delta=x-prev(x,1)
    active=delta[...,:7].abs().sum(-1)>.001
    interest=(.18+active.float()+.55*y[...,8]+.45*y[...,9])*v
    w=lambda z:(interest*z).sum()/interest.sum()
    joint=e[...,:6].abs().mean(-1)
    finger=e[...,6:].abs().mean(-1)
    cl=F.binary_cross_entropy_with_logits(evt,y[...,8:10],reduction='none').mean(-1)
    step=1000.*(e-prev(e,1)).abs().mean(-1)
    value=1.8*torch.log1p(650.*joint)+torch.log1p(2.*proj)+1.55*torch.log1p(520.*finger)+.44*cl+.18*step.log1p()
    return w(value),[w(proj),w(1000.*joint),w(1000.*finger),w(cl)]
def fit(tag,fold,count,batch,probe):
    torch.manual_seed(394);torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    net=Response().cuda()
    avg=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda m:list(m.parameters())+[z for z in m.buffers() if z.dtype==torch.float]
    a,b=params(avg),params(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.00085,fused=True,weight_decay=.003)
    ds=load(fold,probe)
    t=time.monotonic()
    for i in range(1,count+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00085*min(1.,(i+10)/85)*(.06+.94*(1.+math.cos(i*math.pi/count))*.5)
        j=torch.randint(len(ds[-1]),(batch,),device='cuda')
        f,c,x,d,y,v=[z[j]for z in ds[:-1]]
        with torch.autocast('cuda',torch.bfloat16):out=net(f,c,x)
        l,m=loss(out,x,d,y,v)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.02,2/(i+2)))
        if i in (1,30,count)or i%400==0:
            print('it',i,round(l.item(),4),[round(k.item(),4) for k in m],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
    with (root/(tag+'_'+str(count)+'.pt')).open('xb')as f:
        torch.save(dict(state=avg.state_dict(),keys=ds[-1],fold=fold),f)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

