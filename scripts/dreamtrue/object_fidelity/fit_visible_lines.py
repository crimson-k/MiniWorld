"""Supervise link material in all complete training videos. Measured poses are never network inputs."""
from fit_temporal_material import precache,make_teacher,root,nn,F,mean
from fit_semantic_appearance import semantic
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
    xy=uv[idx.cpu()].to(device="cuda").permute(0,3,1,2).float()
    return (current,ref,arm,prev,mask0,cmd_pose,fields[idx].permute(0,3,1,2).float()/255.,tf[idx]),gt,mask,xy
# Model a family of soft optical transfer functions, independent of the evaluation codec.
# Reconstruct the *uncorrupted* training image as well, to protect clean pixels.
def sensor(x,level):
    n=len(x)
    p=torch.rand(n//2,3,1,1,device=x.device).repeat(2,1,1,1)
    a=F.avg_pool2d(x,(3,1),1,(1,0),count_include_pad=False)
    b=F.avg_pool2d(x,(1,3),1,(0,1),count_include_pad=False)
    q=x+(a-x)*(p[:,:1]*.42)+(b-x)*(p[:,1:2]*.42)
    return x+(q-x)*level*(p[:,2:]>.12)
def structure(x):
    q=x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:3]*.299
    a,b=q[:, :,1:,:-1]-q[:,:,:-1,:-1],q[:, :,:-1,1:]-q[:,:,:-1,:-1]
    # The local 2x2 structure tensor reports contrast and direction without
    # requiring that a single uncertain subpixel is the edge itself.
    m=torch.cat([a*a,b*b,a*b],1)
    p=F.avg_pool2d(m,7,3,3,count_include_pad=False)
    m=p/(p[:,:1]+p[:,1:2]+.0001).sqrt()
    return m
def line_cost(frame,label,weight):
    a,b=structure(frame),structure(label)
    w=F.avg_pool2d(weight[:,:,:-1,:-1],7,3,3,count_include_pad=False)
    # Also match the *change* of these line features between two times.
    err=a-b
    p,q=err.chunk(2)
    return mean(err.abs(),w)+.35*mean((p-q).abs(),sum(w.chunk(2)))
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
    observed=sensor(y,float(sys.argv[5]))
    appearance,velocity_features,identity,variation=semantic(teacher,observed,gt,full)
    material=line_cost(y,gt,.04+area)
    strict=line_cost(observed,gt,.04+area)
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
    loss+=3.0*identity+1.45*variation+9.*material+8.*strict
    surface=mean((light-gt).abs(),cov.pow(3)*(1.-F.max_pool2d(visible,5,1,2)))
    loss+=2.1*surface
    return loss,[material,strict,surface,identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
def run(tag,steps,batch,probe,mode):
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
    opt=torch.optim.AdamW(net.parameters(),.000074,weight_decay=.001,fused=True)
    ds=precache(probe,mode)
    ds=(*ds[:3],ds[3].cpu(),*ds[4:]);torch.cuda.empty_cache()
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000074*scale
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
                torch.save(dict(sensor=float(sys.argv[5]),model=avg.state_dict(),mode=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
