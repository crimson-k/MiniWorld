"""Supervise link material in all complete training videos. Measured poses are never network inputs."""
from fit_temporal_material import precache,make_teacher,root,nn,F,mean
from multiscale_percept import semantic,make_teacher
from link_materials import LinkMaterials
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
    return loss,[surface,identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
# Training-only augmentation of the model's own forecast. The region comes from predicted command geometry.
@torch.no_grad()
def perturb(inputs,p,generator):
    x,ref,cmd,prev,m0,pose,fields,tf=inputs
    b,_,h,w=x.shape
    def variance(*tail):
        return torch.randn((b//2,*tail),device=x.device,generator=generator).repeat(2,*([1]*len(tail)))
    def rand(low,high):
        return torch.empty((b//2,1,1,1),device=x.device).uniform_(low,high,generator=generator).repeat(2,1,1,1)
    from read_visible_view import xy
    center=xy(pose[:,:3])
    grid=torch.stack(torch.broadcast_tensors(torch.arange(w,device=x.device)[None,:],torch.arange(h,device=x.device)[:,None]),-1)[None].float()
    delta=grid-center[:,None,None]
    span=rand(23,57)
    area=torch.exp(-.5*(delta.square().sum(-1,True)/span.square()))
    strength=rand(0,1)
    # The same error source influences both times in a temporal pair.
    active=(rand(0.,1.)<p).float()
    drift=variance(1,1,2)*rand(1.5,9.)
    warp=F.interpolate(variance(2,6,8),size=(h,w),mode='bilinear',align_corners=False).permute(0,2,3,1)*rand(.8,4.)
    uv=grid+(warp+drift)*area
    uv=(uv+.5)/grid.new_tensor([w*.5,h*.5])-1.
    combined=torch.cat([x,prev],1)
    wrong=F.grid_sample(combined,uv,padding_mode='border',align_corners=False)
    alpha=(area.permute(0,3,1,2)*1.35).clamp(0,1)
    distinct=torch.where(strength<.24,.55*combined+.45*wrong,wrong)
    distinct=torch.where(strength>.70,F.avg_pool2d(combined,7,1,3,count_include_pad=False),distinct)
    distinct=torch.where(strength>.89,torch.cat([ref,ref],1),distinct)
    gain=active*alpha
    rgb=combined+gain*(distinct-combined)
    return (rgb[:,:3],ref,cmd,rgb[:,3:],m0,pose,fields,tf)

def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    generator=torch.Generator(device="cuda").manual_seed(83171)
    teacher=make_teacher(mode)
    net=LinkMaterials(True).cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'actorVideo_2500.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith(('static_texture.','material_id.','priors.','render_final.'))for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.000065,weight_decay=.001,fused=True)
    ds=precache(probe,mode)
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000065*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch,True)
        inp=perturb(inp,float(sys.argv[5]),generator)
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
                torch.save(dict(model=avg.state_dict(),mode="movie",instructor=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
