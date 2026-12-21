"""Paired signal tests with an independent frozen ViT-S/14 and multiscale scene windows.
No benchmark encoder, inference inputs or evaluators are imported.
The feature targets and initial training checkpoint both come from the 432 fitting videos.
"""
from fit_fine_arm import precache,sample
from fine_arm import FineArm
from fit_causal_surface import root,mean
from patch_feature_teacher import make_teacher,zoom,compare
import math,sys,time,torch,copy
from torch import nn
from torch.nn import functional as F
def semantic(teacher,x,gt,full):
    # Shared jitter of the zoom, colour response, and optical sharpness for each pair.
    rec,source,fg=zoom(x,gt,full,True)
    n=len(x)
    adjust=torch.rand((n//2,5,1,1),device=x.device).repeat(2,1,1,1)-.5
    def extract(z):
        z=z+.32*adjust[:,3:4]*(z-F.avg_pool2d(z,3,1,1,count_include_pad=False))
        z=z*(1+.15*adjust[:,:3])+.04*adjust[:,4:]
        z=(z[:,[2,1,0]].clamp(0,1)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
        z=teacher.prepare_tokens_with_masks(z)
        tokens=[]
        for i,b in enumerate(teacher.blocks):
            z=b(z)
            if i in (2,5,8,10):
                tokens.append(F.normalize(teacher.norm(z[:,1:]).float(),dim=-1))
        # Semantic identity, compared to the actual training image (no temporal freezing).
        item=F.layer_norm(teacher.norm(z[:,0]).float(),[384])
        return tokens,item
    with torch.no_grad():r,s=extract(source)
    p,t=extract(rec)
    w=.25+F.avg_pool2d(fg,14,14).flatten(1)
    err=rec.new_zeros(())
    dyn=rec.new_zeros(())
    for i,j in zip(r,p):
        d=i-j
        err=err+((d**2).sum(-1)*w).sum()/w.sum()
        left,right=d.chunk(2)
        shared=torch.minimum(*w.chunk(2))
        dyn=dyn+((left-right).square().sum(-1)*shared).sum()/shared.sum()
    # Render whole appearance and agree with the actual *change* of a feature over time.
    semantic_loss=F.smooth_l1_loss(t,s,beta=.25)
    a,b=(t-s).chunk(2)
    change=F.smooth_l1_loss(a,b,beta=.35)
    return .25*err,.25*dyn,semantic_loss,change
def bridge(net,teacher,mode,inp,gt,masks,xy):
    x,ref,cmd,prev,mask0,pose,fields=inp
    rec,logit,uv,off,occ,warp,alpha=net(*inp)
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
    if mode=='perceptual':loss+=2.8*identity+1.4*variation
    return loss,[identity,variation,global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=FineArm().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'fineArmFields_2000.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and not missing
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00007,weight_decay=.001,fused=True)
    ds=precache(probe,mode)
    if not probe:assert set(ds[-1])==set(seed['keys'])
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00007*scale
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
                torch.save(dict(model=avg.state_dict(),mode=mode,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])
