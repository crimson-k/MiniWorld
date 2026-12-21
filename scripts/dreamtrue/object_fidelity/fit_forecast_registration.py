"""Use the same estimated pose, RGB context and supervision for the direct control and the volume."""
from fuse_texel_volume import *
from fit_texel_canonical import loadset,mean,cache,np
from invert_texel_volume import plane
def calibrated(train,tag):
    codes=[]; q=[]; shift=[]
    for name in train[-1]:
        with np.load(cache/('calibration_'+tag)/(name+'.npz'))as item:
            codes.append(item['latent']);q.append(item['orientation']);shift.append(item['shift'])
    return tuple(torch.tensor(np.array(x),device='cuda',dtype=torch.float)for x in [codes,q,shift])
def get_inputs(ds,batch):
    x,c,y,u,m,f,top,flow,idx,n,keys=ds
    k=torch.randint(n,(batch//2,),device='cuda')
    s=torch.randint(1,4,k.shape,device='cuda')
    p=torch.where((k>=s)&(idx[k]==idx[(k-s).clamp_min(0)]),k-s,k+s)
    assert torch.equal(idx[p],idx[k])
    k=torch.cat([p,k]);j=idx[k];pos=c[k]
    unpack=lambda a:a.permute(0,3,1,2).float()
    norm=lambda a:unpack(a)/255.
    g=norm(y[k])
    item=m[k].clone()
    item[:,:3]+=torch.randn_like(item[:,:3])*.0024
    return k,j,(norm(x[k]),flow[k].float()/32.,pos,item,norm(f[j]),top[j]),(g[:,:3],g[:,3:],unpack(u[k]))

from register_forecast import register,ShapeRegister,xy,fix
from fit_camera_measurement import measurements
import sys,time,math,copy
def relative(m,index,n):
    starts=torch.searchsorted(index[:n].contiguous(),index[:n].contiguous())
    R=m[:,3:].reshape(-1,3,3)
    return (m[:,:3],R@R[starts].transpose(-1,-2),m[starts,:3])
def loss(positions,truth,ids):
    target,rot,begin=(a[ids]for a in truth)
    Y=target+(rot@(positions[0][0][:,3:6]-begin)[...,None]).squeeze(-1)
    total=0.;parts=[]
    for j,(p,uncertainty)in enumerate(positions):
        r=p[:,6:15].reshape(-1,3,3)
        d=F.smooth_l1_loss(p[:,:3]*200,Y*200,beta=.45,reduction='none').mean(1)
        probe=p.new_tensor([[1.,0.,.45],[-1.,0.,.45],[0.,1.,.45],[0.,-1.,.45],[0.,0.,1.5],[0.,0.,0.]]).T*.055
        actual=xy((Y[...,None]+rot@probe).transpose(-1,-2))
        gen=xy((p[:,:3,None]+r@probe).transpose(-1,-2))
        duv=(gen-actual).norm(dim=2).mean(1)
        dang=(r-rot).flatten(1).norm(dim=1)*40.51
        err=(xy(p[:,:3])-xy(Y)).norm(dim=1)
        prediction=(duv+.35).log()
        conf=F.smooth_l1_loss(uncertainty.flatten(),prediction.detach(),beta=.5)
        total=total+(.7+.3*j)*(prediction.mean()+.28*torch.log1p(d).mean()+.32*torch.log1p(dang).mean()+.17*conf)
        parts.extend([err.median(),duv.median(),dang.median()])
    return total,parts
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(90929);torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    tagvol='projectedEye_6400'
    vol=read_volume(tagvol)
    model=ShapeRegister().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    params=lambda m:list(m.parameters())+[a for a in m.buffers()if a.dtype==torch.float]
    left,right=params(ema),params(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.00028,fused=True,weight_decay=.005)
    ds=loadset(probe);codes=calibrated(ds,tagvol)
    labels=relative(measurements(ds),ds[-3],ds[-2])
    t=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00028*min(1.,i/175)*(.56+.44*math.cos(i/steps*math.pi))
        opt.zero_grad(set_to_none=True)
        ids,j,input,_=get_inputs(ds,batch)
        images,flow,origin,p,_,_=input
        p=fix(p,torch.randn_like(p[:,:6])*p.new_tensor([1.,1.,.4,.028,.028,.028]))
        with torch.autocast('cuda',torch.bfloat16):
            views=tuple(v[j]for v in codes)
            seq=register(model,vol,images,p,origin,views,int(mode))
        if not torch.isfinite(p).all():raise ValueError("nonfinite input")
        value,parts=loss(seq,labels,ids)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%250==0:
            print(i,round(float(value.detach()),4),[round(float(e.detach()),4)for e in parts],round((time.monotonic()-t)/i,4),torch.cuda.max_memory_reserved()//1048576)
        if (i==steps//2 and not probe)or i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as out:
                torch.save(dict(weight=ema.state_dict(),keys=ds[-1],volume=tagvol,rounds=int(mode)),out)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

