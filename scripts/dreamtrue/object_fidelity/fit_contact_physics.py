"""Train an object trajectory predictor, separating 14-D command features from the labels."""
from command_motion import CommandMotion,xy,axes,rigid_library,prev
from prepare_surface_labels import root as cache,train_examples,nframes,D,key,E
from contact_physics import commands,response_motion,ContactMotion,contact_candidates
from motion_partitions import split
from view_landmarks import landmarks
from surface_patches import root
import torch,copy,sys,math,time,numpy as np
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor

def load_example(r):
    n=nframes(r);k=key(r)+'.npz'
    with np.load(cache/'patch_fit'/k)as p:
        frame=p['ref'][0]
    with np.load(cache/'observation_fit'/k)as obs:
        top=obs['first']
    q,tr=commands(r)
    with np.load(cache/'servo_fit'/k)as servo:
        assert int(servo['fold'])==split(r)
        cmd=response_motion(q,tr,servo['residual'])
    # Training labels only. Do not infer grasp from a gripper angle threshold.
    with np.load(D/r['reward'])as z:
        obj=z['object_pose'][:n,0].astype('f')
        contact=z['gripper_contact_count'][:n,0]>0
    center=obj[:,:3]@E[:,:3].T+E[:,3]
    R=E[:,:3]@Rotation.from_quat(obj[:,[4,5,6,3]]).as_matrix()
    dR=R@R[:1].transpose(0,2,1)
    target=np.column_stack([center,dR.reshape(n,9),contact]).astype('f')
    return frame,top,cmd,target

def load(probe):
    pool=sorted(train_examples(),key=nframes,reverse=True)
    n=max(map(nframes,pool));b=len(pool)
    zero=lambda *s:torch.zeros(s,device='cuda')
    a=zero(b,n,2,17);y=zero(b,n,14);valid=zero(b,n)
    ref=zero(b,5,64,64);top=zero(b,2)
    t=time.monotonic()
    if probe:pool=pool[:18]
    with ThreadPoolExecutor(3)as tp:
        for i,(f,base,c,q)in enumerate(tp.map(load_example,pool)):
            k=len(c)
            ref[i]=F.avg_pool2d(torch.from_numpy(f).cuda().permute(2,0,1).float()/255.,2)
            top[i].copy_(torch.from_numpy(base));valid[i,:k]=1.
            for u,z in ((a,c),(y,q)):
                u[i,:k].copy_(torch.from_numpy(z));u[i,k:]=u[i,k-1:k]
    print('load',len(pool),n,int(valid.sum().item()),round(time.monotonic()-t,2),flush=True)
    priors=contact_candidates(a)
    return ref,top,a,priors,y,valid,[key(r)for r in pool]

def batch(data,n):
    idx=torch.randint(len(data[-1]),(n,),device='cuda')
    ref,top,a,lib,y,valid=[z[idx]for z in data[:-1]]
    return (ref,top,a,lib),y,valid

def objective(motion,pred,target,valid):
    center,R,p0,quality=pred
    priors,turns,logits,evt=motion.aux;motion.aux=None
    gt=target[:,:,:3];rot=target[:,:,3:12].reshape(*gt.shape[:2],3,3)
    norm=lambda x:x.norm(dim=-1)
    arc=lambda x:x.norm(dim=(-1,-2))*.7071
    def spatial(v):return (v*valid).sum()/valid.sum()
    dist=norm(xy(center)-xy(gt))
    ang=arc(R-rot)
    dep=(center[:,:,2]-gt[:,:,2]).abs()
    # The transform cost at train time supervises *which* hypothesis is appropriate.
    alt=norm(priors.detach()-gt[:,:,None])+arc(turns-rot[:,:,None])*.046
    gate=(-alt/.005).softmax(-1)
    selection=-(gate*logits.log_softmax(-1)).sum(-1)
    delta=norm(gt-prev(gt,1))+.04*arc(rot-prev(rot,1))
    moving=(delta>.001)
    active=(norm(gt-gt[:,:1])+.04*arc(rot-motion.eye)>.002)
    importance=.55+.45*active.float()+.65*moving.float()
    orientation=18.*(landmarks(center,R)-landmarks(gt,rot)).abs().mean((-1,-2))
    reg=torch.log1p(dist)+1.1*torch.log1p(dep*110.)+1.55*torch.log1p(ang*9.)+.43*torch.log1p(orientation)
    delta_error=(center-prev(center,2))-(gt-prev(gt,2))
    theta_error=(R-prev(R,2))-(rot-prev(rot,2))
    dynamics=torch.log1p(500.*norm(delta_error))+.8*torch.log1p(18.*arc(theta_error))
    correct=((dist<4.)&(ang<.1745)&(dep<.02))
    expected=torch.cat([correct[...,None].float(),moving[...,None].float(),target[:,:,12:14]],-1)
    distinguish=F.binary_cross_entropy_with_logits(evt,expected,reduction='none').mean(-1)
    seed=torch.log1p(norm(xy(p0)-xy(gt[:,0])))+torch.log1p(135.*norm(p0-gt[:,0]))
    loss=spatial((reg+.23*dynamics+.24*selection+.48*distinguish)*importance)+.85*seed.mean()
    return loss,torch.stack([spatial(dist),spatial(ang)*57.296,spatial(correct.float()),spatial(moving.float()),spatial(dynamics),seed.mean()])
def run(tag,count,bs,rigid,probe):
    torch.set_num_threads(1);torch.manual_seed(7642)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    net=ContactMotion().cuda()
    init=net.initialize()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    a,b=params(avg),params(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.00028,weight_decay=.004,fused=True)
    ds=load(probe)
    assert set(ds[-1]).issubset(init)
    t=time.monotonic()
    for i in range(1,count+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00028*min(1.,(i+8)/120)*(.1+.9*(math.cos(math.pi*i/count)+1)*.5)
        inputs,target,valid=batch(ds,bs)
        with torch.autocast('cuda',torch.bfloat16):pred=net(*inputs)
        loss,quality=objective(net,pred,target,valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.019,2/(i+2)))
        if i in (1,40,count) or i%300==0:
            print(i,round(loss.item(),4),quality.detach().cpu().numpy().round(3).tolist(), 'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i==count or (i==count//2 and not probe):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as fp:
                torch.save(dict(weights=avg.state_dict(),keys=ds[-1],rigid=rigid),fp)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--no-rigid'not in sys.argv,'--probe'in sys.argv)

