"""Fit a joint renderer with cross-fitted dynamics and visibility supervision."""
from joint_surface_frame import JointRender
from fit_causal_surface import loadset,root,mean,role
from fit_surface_refinement import instructor
from fit_visible_texture import near_loss
from prepare_surface_labels import root as cache,train_examples,key
from motion_partitions import split
from concurrent.futures import ThreadPoolExecutor
import torch,numpy as np,sys,math,time,copy
from torch.nn import functional as F
from torch import nn

def precache(probe):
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
        return i,q,sx,sy,m
    t=0
    with ThreadPoolExecutor(3)as tp:
        for i,v,x,y,m in tp.map(load,[i for i,c in enumerate(counts)if c]):
            assert len(v)==counts[i]
            pose[t:t+len(v)]=v
            masks[i,y:y+128,x:x+128]=m
            t+=len(v)
    assert t==n
    return (buf,first,group,uv,n,torch.from_numpy(masks).cuda(),torch.from_numpy(pose).cuda(),keys)
def sample(ds,batch):
    buf,first,group,uv,n,ms,pose,_=ds
    idx=torch.randint(n,(batch,),device='cuda')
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
    appearance=near_loss(teacher,y,gt,full)
    loss=.32*global_error+42*velocity+3*tex+5*wave+.23*seg+.85*appearance
    loss+=.065*registration+.6*photometric+.08*available+.002*mean(off.abs(),ok)
    return loss,[global_error,velocity,tex,seg,appearance,registration,photometric]
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=instructor() if mode!='simple' else None
    net=JointRender().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'close_detail_1200.pt',map_location='cpu',weights_only=False)
    missing,extra=net.load_state_dict(seed['model'],strict=False)
    assert not extra and all(k.startswith(('guide.','surface.','light.'))for k in missing)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00018,weight_decay=.001,fused=True)
    ds=precache(probe)
    if not probe:assert set(ds[-1])==set(seed['keys'])
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00018*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch)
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
