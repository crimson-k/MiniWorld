"""Matched temporal appearance training using either issued FK or out-of-fold corrected FK."""
from temporal_material import RegisteredViews,relative
from hand_response import commands as commanded_fk,tracked as follow
from fit_causal_surface import loadset,root,mean,role
from fit_surface_refinement import instructor
from fit_visible_texture import near_loss
from prepare_surface_labels import root as cache,train_examples,key
from motion_partitions import split
from concurrent.futures import ThreadPoolExecutor
import torch,numpy as np,sys,math,time,copy
from torch.nn import functional as F
from torch import nn

def precache(probe,mode,limit):
    ds=loadset(probe,limit)
    buf,first,group,uv,n,keys=ds
    counts=torch.bincount(group[:n],minlength=len(keys)).cpu().tolist()
    by_key={key(r):r for r in train_examples()}
    assert set(by_key)>=set(keys)
    pose=np.zeros((n,16),'f')
    transforms=np.zeros((n,20,3,4),'f')
    masks=np.zeros((len(keys),240,320),'u1')
    def load(i):
        k=keys[i]+'.npz'
        with np.load(cache/'motion_fit'/k)as u,np.load(cache/'patch_fit'/k)as v,np.load(cache/'observation_fit'/k)as h:
            assert int(u['fold'])==split(by_key[keys[i]])
            q=u['pose'][::4]
            sx,sy=h['first'].astype('i').tolist()
            m=v['ref'][0,...,4]
        if mode!='none':
            with np.load(cache/'servo_fit'/k)as a:
                assert int(a['fold'])==split(by_key[keys[i]])
                arm=a['rgba']
                action,nominal=commanded_fk(by_key[keys[i]])
                matter=follow(nominal,action[:,:,6],a['residual'])[0][::4].reshape(-1,20,3,4)
        else:arm=None
        return i,q,sx,sy,m,arm,matter
    layers=torch.zeros((len(buf),240,320,8),dtype=torch.uint8,device='cuda')
    from servo_fields import Fields,commands,tracked
    render=Fields() if probe else None
    t=0
    with ThreadPoolExecutor(3)as tp:
        for i,v,x,y,m,arm,tf in tp.map(load,[i for i,c in enumerate(counts)if c]):
            assert len(v)==counts[i]
            pose[t:t+len(v)]=v
            transforms[t:t+len(v)]=tf
            if arm is not None:buf[t:t+len(v),:,:,6:10].copy_(torch.from_numpy(arm))
            path=cache/'field_fit'/(keys[i]+'.npy')
            if probe and not path.is_file():
                q,tr=commands(by_key[keys[i]])
                with np.load(cache/'servo_fit'/(keys[i]+'.npz'))as item:
                    raw=render(tracked(tr,q[:,:,6],item['residual']),slice(None,None,4))
            else:raw=np.load(path)
            assert raw.shape==(len(v),240,320,8)
            layers[t:t+len(v)].copy_(torch.from_numpy(raw))
            masks[i,y:y+128,x:x+128]=m
            t+=len(v)
    assert t==n
    return (buf,first,group,uv,n,torch.from_numpy(masks).cuda(),torch.from_numpy(pose).cuda(),layers,torch.tensor(transforms,device='cuda'),keys)
from patch_feature_teacher import make_teacher,compare


from prepare_surface_labels import native
import hashlib
from decoder_states import LatentLayers
from fit_semantic_appearance import semantic
def states(ds,probe):
    buf,first,group,uv,n,ms,pose,fields,tf,keys=ds
    starts=torch.bincount(group[:n],minlength=len(keys)).cpu().numpy()
    off=torch.as_tensor(starts.cumsum()-starts,device='cuda')
    lat=torch.empty((len(buf),48,15,20),device='cuda',dtype=torch.float16)
    def get(i):
        fname=keys[i]+'.npz'
        base=native
        if not(native/fname).exists():
            base=cache/'generator_states'
            assert (base/(keys[i]+'.json')).is_file(),fname
        with np.load(base/fname)as z:
            assert str(z['step']).endswith('00004000.pt')
            zt=z['latent'][0].transpose(1,0,2,3)
            frames=z['bgr'] if base!=native else None
            return zt,frames
    p=0
    ids=np.flatnonzero(starts)
    with ThreadPoolExecutor(2)as tp:
        tasks=[tp.submit(get,i)for i in ids[:3]]
        for j,i in enumerate(ids):
            a,raw=tasks.pop(0).result()
            if j+3<len(ids):tasks.append(tp.submit(get,ids[j+3]))
            assert starts[i]==len(a)
            lat[p:p+len(a)].copy_(torch.from_numpy(a))
            if raw is not None:
                indexes=np.arange(len(a))*4
                buf[p:p+len(a),:,:,:3].copy_(torch.from_numpy(raw[indexes]))
                buf[p:p+len(a),:,:,3:6].copy_(torch.from_numpy(raw[np.maximum(indexes-1,0)]))
            p+=len(a)
    assert p==n
    return *ds[:-1],lat,off,keys
def sample(ds,batch,pair,mode):
    buf,first,group,uv,n,ms,pose,fields,tf,z,off,_=ds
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
    bases=off[group[idx]]
    zl=(z[bases],z[torch.maximum(bases,idx-1)],z[idx]) if mode!="pixel" else None
    return (current,ref,arm,prev,mask0,cmd_pose,fields[idx].permute(0,3,1,2).float()/255.,tf[idx],zl),gt,mask,xy
def bridge(net,teacher,mode,inp,gt,masks,xy):
    x,ref,cmd,prev,mask0,pose,fields,history,forecast=inp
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
def run(tag,steps,batch,probe,mode,limit):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=LatentLayers().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'actorVideo_2500.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith('zpath.')for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    aux=list(net.zpath.parameters())
    base=[p for k,p in net.named_parameters()if not k.startswith("zpath.")]
    opt=torch.optim.AdamW([{"params":base},{"params":aux}],.00015,weight_decay=.001,fused=True)
    ds=states(precache(probe,mode,limit),probe)
    if not probe:assert set(ds[-1]).issubset(set(seed['keys']))
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.000036*scale
        opt.param_groups[1]["lr"]=.00029*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch,True,mode)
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
                torch.save(dict(model=avg.state_dict(),mode=mode,samples=limit,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4],int(sys.argv[5]))
