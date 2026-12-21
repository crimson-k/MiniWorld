"""Supervise link material in all complete training videos. Measured poses are never network inputs."""
from fit_temporal_material import precache,make_teacher,root,nn,F,mean
from fit_semantic_appearance import semantic
from link_materials import LinkMaterials
import math,time,sys,copy,torch
from prepare_surface_labels import root as cache
import numpy as np
def use_posterior(ds,probe):
    group,n,keys=ds[2],ds[4],ds[-1]
    actual=group[:n].cpu().numpy()
    check=np.bincount(actual,minlength=len(keys))
    with np.load(cache/'registered_alignVolume_3400.npz')as z:
        labels=list(z['keys'])
        assert set(labels)==set(keys) and len(labels)==432
        source=z['pose'][:,:16]
        ix=z['index']
        assert source.shape[1]==16 and np.isfinite(source).all()
        subset=[]
        for idx,num in enumerate(check):
            if num==0:continue
            left=np.flatnonzero(ix==labels.index(keys[idx]))
            assert num==len(left)and np.array_equal(left,left[0]+np.arange(num))
            subset.append(source[left])
        selected=np.concatenate(subset)
    prediction=torch.as_tensor(selected,dtype=torch.float32,device='cuda')
    assert len(prediction)==n
    # Reject ordering mistakes in the cached predicted poses. The original predicted
    # camera location does not change under registration.
    err=(ds[6][:,3:6]-prediction[:,3:6]).abs().amax()
    assert err<.0001,err
    return (*ds[:6],prediction,*ds[7:])
def sample(ds,batch,pair):
    buf,first,group,uv,n,ms,pose,fields,tf,_=ds
    idx=torch.randint(n,(batch//2 if pair else batch,),device="cuda")
    if hard:
        candidate=torch.randint(n,(idx.numel(),3),device='cuda')
        roi=pose[candidate]
        activity=(roi[:,:,:3]-roi[:,:,3:6]).norm(dim=-1)+.045*(roi[:,:,6:15]-torch.eye(3,device='cuda').view(1,1,9)).norm(dim=-1)
        weight=.14+.86*(activity/.018).clamp(0.,1.)
        idx=candidate.gather(1,torch.multinomial(weight,1)).flatten()
    if pair:
        step=torch.randint(1,4,idx.shape,device="cuda")
        j=(idx-step).clamp_min(0)
        new=torch.where(group[j]==group[idx],j,idx+step)
        idx=torch.cat([new,idx],0)
    x=buf[idx].permute(0,3,1,2).float()/255.
    ref=first[group[idx]].permute(0,3,1,2).float()/255.
    cmd_pose=pose[idx].clone()
    if not torch.is_grad_enabled():raise ValueError()
    # Camera noise in the training prior, leaving the image evidence untouched.
    cmd_pose[:,:3]+=torch.randn_like(cmd_pose[:,:3])*.0015
    mask0=ms[group[idx]][:,None].float()/255.
    current,prev,arm,gt,mask=x.split([3,3,4,3,2],1)
    xy=uv[idx].permute(0,3,1,2).float()
    return (current,ref,arm,prev,mask0,cmd_pose,fields[idx].permute(0,3,1,2).float()/255.,tf[idx]),gt,mask,xy
def bridge(net,teacher,mode,inp,gt,masks,xy):
    x,ref,cmd,prev,mask0,pose,fields,history=inp
    rec,logit,uv,off,occ,warp,alpha,light=net(*inp)
    ok=xy[:,2:]
    mapped=(uv+1)*net.centre-.5
    registration=mean((mapped.permute(0,3,1,2)-xy[:,:2]/32.).abs().log1p(),ok)
    photometric=mean((warp-gt).abs(),ok)
    visible,full=masks.split(1,1)
    area=F.max_pool2d(full,9,1,4)
    available=mean(F.binary_cross_entropy_with_logits(occ,ok,reduction='none'),.02+area)
    gray=(rec*rec.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,keepdim=True)
    y=gray+F.interpolate(F.avg_pool2d(rec-gray,2),scale_factor=2,mode='nearest')
    label=F.binary_cross_entropy_with_logits(logit,masks,reduction='none')
    seg=mean(label,.025+area)
    rgb=y-gt
    # Weight the matching error by the full object region only inside the training objective.
    global_error=torch.log1p(rgb.square().mean((1,2,3))/.00006).mean()
    velocity=mean((rec-gt).square(),.045+area)
    tex=mean((rgb[:,:,1:]-rgb[:,:,:-1]).abs(),.025+area[:,:,1:])+mean((rgb[:,:,:,1:]-rgb[:,:,:,:-1]).abs(),.025+area[:,:,:,1:])
    wave=mean((rgb-F.avg_pool2d(rgb,5,1,2)).abs(),.025+area)
    appearance,velocity_features,identity,variation=semantic(teacher,y,gt,full)
    def bands(frame):
        lum=frame[:,0:1]*.114+frame[:,1:2]*.587+frame[:,2:3]*.299
        high=lum-F.avg_pool2d(lum,3,1,1,count_include_pad=False)
        med=lum-F.avg_pool2d(lum,7,1,3,count_include_pad=False)
        z=torch.cat((high,med),1)
        return torch.sqrt(F.avg_pool2d(z.square(),9,3,4)+.00005)
    contrast=mean((bands(y)-bands(gt)).abs(),F.avg_pool2d(area+.018,9,3,4))
    loss=.32*global_error+42*velocity+3*tex+5*wave+.23*seg+2.4*appearance+.64*velocity_features+9.*contrast
    loss+=.065*registration+.6*photometric+.08*available+.002*mean(off.abs(),ok)
    # Give depth-discontinuity edges distinct supervision only in training.
    cov=fields[:,3:4]
    edge=F.max_pool2d(cov,5,1,2)+F.max_pool2d(-cov,5,1,2)
    weight=(edge+.1*cov)*(.11+fields[:,7:8]+area)
    loss+=7.*mean(rgb.abs(),weight)+5.*mean((rgb-F.avg_pool2d(rgb,5,1,2)).abs(),weight)
    loss+=2.8*identity+1.4*variation
    surface=mean((light-gt).abs(),cov.pow(3)*(1.-F.max_pool2d(visible,5,1,2)))
    loss+=2.1*surface
    return loss,[surface,identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
hard=False
def run(tag,steps,batch,probe,mode):
    global hard
    hard='--motion'in sys.argv
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=LinkMaterials(mode=='movie').cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'actorVideo_2500.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith(('static_texture.','material_id.','priors.','render_final.'))for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.000081,weight_decay=.001,fused=True)
    ds=use_posterior(precache(probe,mode),probe)
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000081*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch,True)
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=bridge(net,teacher,mode,inp,labeled,masks,xy)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(loss.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(posterior="alignVolume_3400",moving=hard,model=avg.state_dict(),mode=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
