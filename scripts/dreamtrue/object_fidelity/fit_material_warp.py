"""Matched temporal appearance training using either issued FK or out-of-fold corrected FK."""
from material_warp import MaterialWarp
from fit_causal_surface import loadset,root,mean,role
from fit_surface_refinement import instructor
from fit_visible_texture import near_loss
from prepare_surface_labels import root as cache,train_examples,key
from motion_partitions import split
from concurrent.futures import ThreadPoolExecutor
import torch,numpy as np,sys,math,time,copy
from torch.nn import functional as F
from torch import nn

def precache(probe,mode):
    ds=loadset(probe)
    buf,first,group,uv,n,keys=ds
    counts=torch.bincount(group[:n],minlength=len(keys)).cpu().tolist()
    by_key={key(r):r for r in train_examples()}
    assert set(by_key)==set(keys)
    pose=np.zeros((n,16),'f')
    masks=np.zeros((len(keys),240,320),'u1')
    def load(i):
        k=keys[i]+'.npz'
        with np.load(cache/'motion_fit'/k)as u,np.load(cache/'patch_fit'/k)as v,np.load(cache/'observation_fit'/k)as h:
            assert int(u['fold'])==split(by_key[keys[i]])
            q=u['pose'][::4]
            sx,sy=h['first'].astype('i').tolist()
            m=v['ref'][0,...,4]
        if mode=='corrected':
            with np.load(cache/'servo_fit'/k)as a:
                assert int(a['fold'])==split(by_key[keys[i]])
                arm=a['rgba']
        else:arm=None
        return i,q,sx,sy,m,arm
    t=0
    with ThreadPoolExecutor(3)as tp:
        for i,v,x,y,m,arm in tp.map(load,[i for i,c in enumerate(counts)if c]):
            assert len(v)==counts[i]
            pose[t:t+len(v)]=v
            if arm is not None:buf[t:t+len(v),:,:,6:10].copy_(torch.from_numpy(arm))
            masks[i,y:y+128,x:x+128]=m
            t+=len(v)
    assert t==n
    return (buf,first,group,uv,n,torch.from_numpy(masks).cuda(),torch.from_numpy(pose).cuda(),keys)
from patch_feature_teacher import make_teacher,compare

def sample(ds,batch,pair):
    buf,first,group,uv,n,ms,pose,_=ds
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
    return (current,ref,arm,prev,mask0,cmd_pose),gt,mask,xy
def bridge(net,teacher,mode,inp,gt,masks,xy):
    x,ref,cmd,prev,mask0,pose=inp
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
    appearance,velocity_features=compare(teacher,y,gt,full,True)
    def bands(frame):
        lum=frame[:,0:1]*.114+frame[:,1:2]*.587+frame[:,2:3]*.299
        high=lum-F.avg_pool2d(lum,3,1,1,count_include_pad=False)
        med=lum-F.avg_pool2d(lum,7,1,3,count_include_pad=False)
        z=torch.cat((high,med),1)
        return torch.sqrt(F.avg_pool2d(z.square(),9,3,4)+.00005)
    contrast=mean((bands(y)-bands(gt)).abs(),F.avg_pool2d(area+.018,9,3,4))
    # Pull a transported patch toward a *nearby* real feature. This is one-to-many: no demand
    # to average conflicting high frequencies at one exact projected pixel.
    def near(x,y):
        # Half-resolution descriptors with a 3x3 neighbourhood, centered and contrast sensitive.
        def desc(p):
            return F.pixel_unshuffle(p-F.avg_pool2d(p,5,1,2,count_include_pad=False),2)
        e,f=desc(x),desc(y)
        b,c,h,w=e.shape
        v=F.unfold(f,3,padding=1).view(b,c,9,h,w)
        q=(v-e.unsqueeze(2)).abs().mean(1)
        d=(q+.009*(q.new_tensor([1.,.6,1.,.6,0.,.6,1.,.6,1.]))[None,:,None,None]).min(1,keepdim=True)[0]
        return mean(d,F.avg_pool2d(.015+area,2))
    local=near(y,gt)+.5*near(gt,y)
    loss=.32*global_error+44*velocity+2.5*tex+2*wave+.23*seg+2.25*appearance+.65*velocity_features+12.*contrast+8.*local
    loss+=.066*registration+.69*photometric+.112*available+.002*mean(off.abs(),ok)
    return loss,[global_error,velocity,tex,seg,appearance,registration,photometric,velocity_features,contrast]
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=MaterialWarp(transfer='--plain' not in sys.argv).cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'servoTime_1000.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith(('pre.','register.','cctx.','merge.','refine.'))for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.000134,weight_decay=.001,fused=True)
    ds=precache(probe,'corrected')
    if not probe:assert set(ds[-1])==set(seed['keys'])
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000134*scale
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
