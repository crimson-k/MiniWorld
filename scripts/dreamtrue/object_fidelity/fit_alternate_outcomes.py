"""Supervise link material in all complete training videos. Measured poses are never network inputs."""
from fit_temporal_material import precache,make_teacher,root,nn,F,mean
from fit_semantic_appearance import semantic
from link_materials import LinkMaterials
import math,time,sys,copy,torch
from prepare_surface_labels import train_examples
from appearance_fk import arm_frames
from rgb_io import key
import numpy as np
def match_branches(ds,trial):
    table={key(r):r for r in train_examples()}
    hist={}
    buf,ref,group,_,n,*_,keys=ds
    group=group[:n].cpu().numpy()
    tgt=np.arange(n,dtype='i8')
    for i in np.unique(group):
        row=table[keys[i]]
        x=np.flatnonzero(group==i)
        cmd=arm_frames(row,np.arange(len(x))*4)
        center=cmd[...,:3]
        basis=cmd[...,3:12].reshape(*center.shape[:2],3,3)
        q=np.concatenate((center*100.,basis.reshape(len(x),2,9)*4.,cmd[...,12:]*2.),-1)
        hist.setdefault(row['pair'],[]).append((i,x,q.reshape(len(x),-1)))
    if not trial:assert len(hist)==216 and all(len(p)==2 for p in hist.values())
    rms=[]
    for members in hist.values():
        if len(members)<2:continue
        for i in range(2):
            ii,src,a=members[i];ij,dst,b=members[1-i]
            rms.append(float((ref[ii].float()-ref[ij].float()).abs().mean()))
            distance=((a[:,None]-b[None])**2).sum(-1)
            dt=np.abs(np.arange(len(a))[:,None]-np.arange(len(b))[None])
            # A plausible alternate outcome with the closest robot pose from the other branch.
            j=(distance+np.minimum(dt,40)**2*.016).argmin(1)
            tgt[src]=dst[j]
    print('matched pairs',len(rms)//2,'median initial rgb difference',np.median(rms)if rms else 0,flush=True)
    return torch.from_numpy(tgt).cuda()
def counterexample(inputs,images,rate):
    curr,ref,cmd,prev,mask,pose,fields,tf=inputs
    other,old,arm=images.split([3,3,4],1)
    b=len(curr)
    # Visibility of the commanded robot is not corrupted. Protect both arm silhouettes.
    occ=F.max_pool2d((arm[:,3:4]+cmd[:,3:4]).clamp(0.,1.),7,1,3)
    p=(torch.rand(b//2,1,1,1,device=curr.device)<rate).repeat(2,1,1,1).float()
    amount=F.avg_pool2d(1.-occ,5,1,2)*p
    now=curr+amount*(other-curr)
    before=prev+amount*(old-prev)
    return now,ref,cmd,before,mask,pose,fields,tf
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
    return idx,(current,ref,arm,prev,mask0,cmd_pose,fields[idx].permute(0,3,1,2).float()/255.,tf[idx]),gt,mask,xy
def bridge(net,teacher,mode,inp,gt,masks,xy,alternative):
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
    oth=alternative[:,10:13]
    other_mask=alternative[:,14:15]
    reg=F.max_pool2d((full+other_mask).clamp(0.,1.),11,1,5)
    # On a branch that did not move, do not invent the other branch's successful follow-through.
    # Apply a bounded ranking margin only where outcomes visibly differ.
    changed=(gt-oth).abs().mean(1,keepdim=True)
    error=(y-gt).abs().mean(1,keepdim=True)
    false=(y-oth).abs().mean(1,keepdim=True)
    margin=F.relu(error+.45*changed-false)
    different=mean(margin,reg*(changed>.045))
    loss+=4.0*different
    return loss,[different,surface,identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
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
    opt=torch.optim.AdamW(net.parameters(),.000069,weight_decay=.001,fused=True)
    ds=precache(probe,mode)
    other=match_branches(ds,probe)
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000069*scale
        opt.zero_grad(set_to_none=True)
        indices,inp,labeled,masks,xy=sample(ds,batch,True)
        alternative=ds[0][other[indices]].permute(0,3,1,2).float()/255.
        inp=counterexample(inp,alternative[:,:10],float(sys.argv[5]))
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=bridge(net,teacher,mode,inp,labeled,masks,xy,alternative)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(loss.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(pair_rate=float(sys.argv[5]),model=avg.state_dict(),mode=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
