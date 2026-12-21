"""Supervise link material in all complete training videos. Measured poses are never network inputs."""
from fit_temporal_material import precache,make_teacher,root,nn,F,mean
from fit_semantic_appearance import semantic
from link_materials import LinkMaterials
from prepare_surface_labels import root as labels,train_examples,key
import numpy as np
def refresh(ds,probe):
    from concurrent.futures import ThreadPoolExecutor
    buf,first,group,uv,n,ms,pose,field,tf,names=ds
    active=torch.bincount(group[:n],minlength=len(names)).cpu().tolist()
    group_by_name={key(r):r for r in train_examples()}
    assert set(group_by_name)==set(names)
    def read(i):
        fname=names[i]+'.npz'
        if probe:
            # The small probe uses the old correspondence loss on missing trial rows.
            path=labels/'stereo_trial'/fname
            if not path.is_file():return None
        else:path=labels/'stereo_fit'/fname
        with np.load(path)as f:q=f['uv']
        assert len(q)==active[i]
        return torch.from_numpy(q)
    first=0;count=0
    with ThreadPoolExecutor(3)as pool:
        ids=[i for i,N in enumerate(active)if N]
        for i,y in zip(ids,pool.map(read,ids)):
            if y is not None:
                uv[first:first+active[i]].copy_(y)
                count+=1
            first+=active[i]
    assert first==n and (probe or count==432)
    if probe and count==0:
        from supervise_stereo import create
        q=create(group_by_name[names[ids[0]]])[0]
        uv[:len(q)].copy_(torch.from_numpy(q))
    print('registered',n,count)
def smooth_grid(grid,ct,d):
    mask=F.avg_pool2d(ct,d,1,d//2)
    return F.avg_pool2d(grid*ct,d,1,d//2)/mask.clamp_min(.001)
def reference_transfer(uv,alpha,warp,gt,xy,center,visible):
    # Fit geometrically smooth local surface patches. Check availability against *training* labels.
    uv=((uv+1.)*center-.5).permute(0,3,1,2)
    ok=xy[:,2:]
    gt_uv=xy[:,:2]/32.
    quality=(warp-gt).abs().mean(1,keepdim=True).detach()
    error=F.avg_pool2d(quality*ok,5,1,2)/F.avg_pool2d(ok,5,1,2).clamp_min(.001)
    reliable=ok*(.80-.6*torch.sigmoid((error-.09)*42.))
    # Preserve details: the learned compositor may decline to use an uncertain sample.
    passed=mean((alpha-reliable).abs(),visible*(.25+.75*ok))
    # The source position must be locally smooth except at a detached depth/texture boundary.
    def edge(h,d):
        diffs=[];directions=[]
        for axis in (2,3):
            p=uv.diff(dim=axis)
            target=gt_uv.diff(dim=axis)
            a=ok.narrow(axis,0,p.shape[axis])*ok.narrow(axis,1,p.shape[axis])
            wt=(target.norm(dim=1,keepdim=True)<3.).float()*a
            # Limit supervision to locally invertible areas of the target.
            diffs.append(mean((p-target).abs().log1p(),wt))
            gd=p.diff(dim=axis)
            pga=target.diff(dim=axis)
            ok2=wt.narrow(axis,0,gd.shape[axis])*wt.narrow(axis,1,gd.shape[axis])*(pga.norm(dim=1,keepdim=True)<1.2).float()
            directions.append(mean(gd.abs().log1p(),ok2))
        return sum(diffs),sum(directions)
    grad,curve=edge(None,None)
    return passed,grad,curve

import math,time,sys,copy,torch
def sample(ds,batch,pair):
    buf,first,group,uv,n,ms,pose,fields,tf,_=ds
    idx=torch.randint(n,(batch//2 if pair else batch,),device="cuda")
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
    cmd_pose[:,:3]+=torch.randn_like(cmd_pose[:,:3])*.002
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
    if mode=="stereo":
        pass_loss,g,c=reference_transfer(uv,alpha,warp,gt,xy,net.centre,visible)
        loss+=.38*pass_loss+.19*g+.12*c+.14*registration+.9*photometric+.12*available
    return loss,[surface,identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=LinkMaterials(True).cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'actorVideo_2500.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith(('static_texture.','material_id.','priors.','render_final.'))for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.000079,weight_decay=.001,fused=True)
    ds=precache(probe,mode)
    if mode in ("stereo","match"):refresh(ds,probe)
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000079*scale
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
                torch.save(dict(model=avg.state_dict(),mode="movie",supervision=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
