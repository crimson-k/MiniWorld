"""Learn per-ray object surface geometry and texture transport on training trajectories."""
from robust_face_motion import FaceMatcher
from texel_canonical import torch,nn,F,Appearance,avg,gradients,chw
from fit_semantic_appearance import semantic
from fit_causal_surface import mean,root
from prepare_surface_labels import train_examples,nframes,key,root as cache
from patch_feature_teacher import make_teacher,compare
from concurrent.futures import ThreadPoolExecutor
import sys,time,copy,math,numpy as np
def loadset(probe):
    directory=cache/('capture_texel_trial'if probe else 'capture_texel_fit')
    pool=sorted(train_examples(),key=nframes,reverse=True)
    keys=list(map(key,pool))
    n=sum((nframes(r)+3)//4 for r in pool)
    def zeros(*s,t=torch.float):return torch.zeros(*s,dtype=t,device='cuda')
    x=zeros(n,128,128,27,t=torch.uint8); y=zeros(n,128,128,5,t=torch.uint8)
    c=zeros(n,2);m=zeros(n,16);idx=zeros(n,t=torch.long)
    u=zeros(n,128,128,3,t=torch.int16)
    f=zeros(len(keys),128,128,5,t=torch.uint8)
    top=zeros(len(keys),2);flow=zeros(n,128,128,2,t=torch.int16)
    def read(i):
        with np.load(directory/(keys[i]+'.npz'))as z:
            values=tuple(z[k]for k in ('images','origin','target','uv','pose','first','top','flow'))
        return values
    valid=[i for i,k in enumerate(keys)if (directory/(k+'.npz')).exists()]
    assert len(valid)>=3 and (probe or len(valid)==432)
    t=time.monotonic();q=0
    with ThreadPoolExecutor(3)as p:
        todo=[p.submit(read,j)for j in valid[:4]]
        for i,j in enumerate(valid):
            arr=todo.pop(0).result()
            if i+4<len(valid):todo.append(p.submit(read,valid[i+4]))
            size=len(arr[0]);s=slice(q,q+size)
            for v,w in zip([x[s],c[s],y[s],u[s],m[s],f[j:j+1],top[j],flow[s]],arr):
                v.copy_(torch.from_numpy(w))
            idx[s]=j;q+=size
    print('cached',len(valid),q,n,round(time.monotonic()-t,2))
    return x,c,y,u,m,f,top,flow,idx,q,[keys[i]for i in valid]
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
    item[:,:3]+=torch.randn_like(item[:,:3])*.0009
    return (norm(x[k]),flow[k].float()/32.,pos,item,norm(f[j]),top[j]),(g[:,:3],g[:,3:],unpack(u[k]))
def loss_fn(model,teacher,inputs,target):
    gt,masks,xy=target
    patch,flow,origin,pose,ref,top=inputs
    pred,s,uv,ok,warp,alpha,colour=model(*inputs)
    valid=xy[:,2:]
    vis,full=masks.chunk(2,1)
    weight=.025+F.max_pool2d(full,13,1,6)
    endpoint=mean(((chw(uv)*64+63.5)-(xy[:,:2]/32.-top[:,:,None,None])).abs().log1p(),valid)
    photo=mean((warp[:,:3]-gt).abs(),valid)
    active=F.binary_cross_entropy_with_logits(ok,valid,reduction='none')
    seg=F.binary_cross_entropy_with_logits(s,masks,reduction='none')
    decision=mean(active,weight)+mean(seg,weight)
    donors=(.96*(1.-4.*avg((warp[:,:3].detach()-gt).abs().mean(1,True),5))).clamp(.04,.91)*valid
    coverage=mean((alpha-donors).abs(),.02+vis)
    lum=(pred*pred.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,True)
    out=lum+F.interpolate(F.avg_pool2d(pred-lum,2),scale_factor=2,mode='nearest')
    delta=out-gt
    rgb=mean(delta.abs(),weight)+.6*mean(delta.square(),weight)
    high=mean(gradients(delta).abs(),weight)+mean(gradients(delta).abs(),vis)
    def energy(z):
        return (avg(gradients(z).square().mean(1,keepdim=True),7)+.00008).sqrt()
    sharp=mean((energy(out)-energy(gt)).abs(),weight)
    p,d,i,v=semantic(teacher,out,gt,full)
    total=.21*endpoint+.65*photo+.13*decision+.58*coverage+13*rgb+5*high+15*sharp+1.5*p+.59*d+3.6*i+1.3*v
    return total,[rgb,photo,sharp,i,v,endpoint,p,high]
def run(tag,steps,batch,probe,kind):
    torch.manual_seed(73219)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    model=FaceMatcher(kind).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    learnable=lambda m:list(m.parameters())+[a for a in m.buffers()if a.dtype==torch.float]
    left,right=learnable(ema),learnable(model)
    train=loadset(probe)
    align='alignVolume_3400'
    with np.load(cache/("registered_"+align+".npz"))as r:
        # The memmap contains only predicted poses. Check clip and frame order independently.
        keys=train[-1]
        lookup={name:int(i)for i,name in enumerate(r["keys"])}
        times={i:np.flatnonzero(r['index']==i)for i in set(lookup.values())}
        align_ids=np.concatenate([times[lookup[name]]for name in keys])
        bank=torch.tensor(r['pose'][align_ids],device="cuda")
        assert len(bank)==train[-2]
        group=train[-3][:train[-2]]
        assert all((r['keys'][r["index"][align_ids]]==np.array(keys)[group.cpu().numpy()]))
        assert torch.isfinite(bank).all()
        train[4][:len(bank)].copy_(bank[:,:16])
    optimizer=torch.optim.AdamW(model.parameters(),.00027,fused=True,weight_decay=.001)
    t=time.monotonic()
    for i in range(1,steps+1):
        optimizer.param_groups[0]['lr']=.00024*min(i/120,1.)*(.6+.4*math.cos(i/steps*math.pi))
        optimizer.zero_grad(set_to_none=True)
        inputs,y=get_inputs(train,batch)
        with torch.autocast('cuda',torch.bfloat16):loss,log=loss_fn(model,teacher,inputs,y)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(2./(i+2),.016))
        if i in (1,10,steps)or i%300==0:
            print(i,'loss',round(float(loss.detach()),3),[round(float(s.detach()),5)for s in log],round((time.monotonic()-t)/i,4),'s/step',torch.cuda.max_memory_reserved()//1048576)
        if i==steps or (not probe and i==steps//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as file:
                torch.save(dict(model=ema.state_dict(),kind=kind,keys=train[-1]),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

