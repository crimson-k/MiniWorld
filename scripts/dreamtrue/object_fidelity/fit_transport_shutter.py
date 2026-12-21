"""All-frame causal reconstruction under natural camera and export degradation.
The recording residual, masks and paired images are loss-only tensors.
Only an independent frozen representation teacher is used, never the benchmark network.
"""
from dense_correspondence import *
from fit_record_transfer import restore as pickup, chroma
from video_patch_motion import smooth
from moving_prior_inputs import surface,fit_observations
from render_moving_radiance import load as points
from render_lit_robot import restore as load_canvas
from prepare_surface_labels import root as cache
from motion_partitions import split
from rgb_io import key,rows
import numpy as np
from clip_material_buffer import get
from clip_material_buffer import load,examples,root
from fit_semantic_appearance import semantic
from patch_feature_teacher import make_teacher
from fit_causal_surface import mean
from torch.nn.utils.parametrizations import spectral_norm as sn
import sys,math,copy,time
def edge(v,k):
    return torch.sqrt(smooth((v-smooth(v,k)).square(),7)+.00001)
def norm(z):return (z.square()+.00002).sqrt()
def image_coverage(x):
    lum=.114*x[:,0:1]+.587*x[:,1:2]+.299*x[:,2:]
    return lum+F.interpolate(F.avg_pool2d(x-lum,2,2),scale_factor=2.,mode="nearest")
def sample_view(mode,out,input,record):
    rec=image_coverage(out)
    if mode not in ("record","reality","photo"):return rec
    # The RGB estimate is always supervised directly too. The second domain uses real measured
    # disturbances of a normal export of the same forecast; neither codec nor file format change.
    w=torch.rand(len(rec)//2,1,1,1,device=rec.device).repeat(2,1,1,1)
    delta=(record-image_coverage(input)).clamp(-.095,.095)
    texture=rec-image_coverage(input)
    residual=(.45*texture+.55*smooth(texture,3))-texture
    out=rec+w*(delta+residual*.52)
    return out

def paired_images(ds,batch,stamps):
    x,y,keys=ds
    photos,uv,group,ref,origins,pose,top,links,start,size=x
    obs,masks,a=y
    # Sample adjacent pairs. No temporal interpolation of RGB.
    g=torch.randint(len(keys),(batch//2,),device='cuda')
    ix=start[g]+(torch.rand(len(g),device='cuda')*(size[g]-1)).long()
    idx=torch.cat([ix,ix+1])
    group_id=group[idx]
    f=idx-start[group_id];lo=f//4
    j=a[group_id]+lo
    k=a[group_id]+torch.minimum(lo+1,(size[group_id]-1)//4)
    mix=(f%4).float()[:,None,None,None]/4.
    alpha=torch.lerp(masks[j].float(),masks[k].float(),mix).permute(0,3,1,2)/255.
    target,rgb=obs[idx].permute(0,3,1,2).float().div_(255.).chunk(2,1)
    prev=torch.maximum(idx[:,None]-idx.new_tensor(stamps),start[group_id,None])
    return get(x,idx,stamps),(target,rgb,alpha),prev
def labels(ds,probe):
    names=ds[-1]
    loaded=[]
    rowsByKey={key(r):r for r in rows('fit')}
    for k in names:
        with np.load(cache/'grip_fit'/(k+'.npz'))as f:
            assert int(f['fold'])==split(rowsByKey[k]);pose=f['pose']
        with np.load(cache/'sensor_trace_fit'/(k+'.npz'))as f:
            gt=f['target'];z=np.c_[gt[:,:3],np.repeat(gt[:1,:3],len(gt),0),gt[:,3:],np.zeros(len(gt),dtype='f')]
            assert len(gt)==len(pose)
        loaded.append(np.c_[pose,z].astype('f'))
    packet=torch.as_tensor(np.concatenate(loaded),device='cuda')
    assert len(packet)==len(ds[0][0])
    return packet

def objective(net,judge,teacher,inputs,labs,gain):
    gt,record,masks=labs
    x,uv,ref,origin,pose,top,tf=inputs
    initial=x[:,0,:3]
    canvas,splat,trace,indices,groups,response,setting=judge
    with torch.no_grad():
        layer=canvas(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
        aux=surface(splat,trace,indices[:,0],groups,origin[:,0],ref,top,True)
        if net.mode!='frequency':
            # Model can train on a damaged view without having to trust it.
            alpha=(torch.rand(len(aux),1,1,1,device=aux.device)>.12).float()
            aux=aux*alpha
    pred,donor,shape,flow,logit,predmask=net.roll(x,layer,aux,uv,ref,trace[0][indices],tf,origin)
    # Approximate the real colour response of the unchanged video writer.
    # Calibration depends on measured recording error, never on evaluation features.
    with torch.autocast('cuda',enabled=False):
        light=pred.float().clamp(0.,1.)
        if setting=='reference':seen=sample_view('record',light,initial,record)
        else:
            org=origin[:,0];lag=origin[:,1]
            old=x[:,1,:3]
            probe,std=response(light,old,org,lag)
            with torch.no_grad():
                initial_probe,_=response(initial,old,org,lag)
                measured=(record-initial_probe).clamp(-.060,.060)
                u=torch.rand(len(pred)//2,1,1,1,device=light.device).repeat(2,1,1,1)
            if setting in ('camera','average'):
                projected=probe+u*measured
                seen=projected if setting=='camera' else .28*light+.72*projected
            elif setting in ('world','screen','still'):
                seen=probe+u*measured+.36*torch.randn_like(probe)*std.detach()
            else:raise ValueError(setting)
    vis,full=masks.chunk(2,1)
    focus=F.max_pool2d(full,11,1,5)
    area=.055+focus+.48*vis
    err=seen-gt
    pixel=mean(norm(err),area)
    raw=mean(norm(pred-gt),area)
    diff=err.chunk(2)
    pair=mean(norm(diff[1]-diff[0]),torch.maximum(*area.chunk(2)))
    texture=mean(norm(err[:,:,1:]-err[:,:,:-1]),area[:,:,1:])+mean(norm(err[:,:,:,1:]-err[:,:,:,:-1]),area[:,:,:,1:])
    power=mean(norm(edge(seen,3)-edge(gt,3))+norm(edge(seen,7)-edge(gt,7)),area)
    fit=mean(err.square(),area)
    aim=mean((pred-gt).square(),area)
    # Penalize color drift at the reference location and novel markings anywhere else.
    appearance,velocity,identity,change=semantic(teacher,seen,gt,full)
    core=14.*pixel+6.*raw+4.*pair+3.*texture+11.*power+26.*fit+26.*aim
    core=core+1.45*appearance+.62*velocity+1.9*identity+.81*change
    maskloss=F.binary_cross_entropy_with_logits(predmask,masks)
    quality=(1.-(donor.detach()-gt).abs().mean(1,True)*5.).clamp(0.,1.)*vis
    trust=F.binary_cross_entropy_with_logits(logit,quality)
    overlap=mean((shape-full).abs(),.18+focus)
    align=mean(norm(donor-gt),vis*shape.detach())
    smooth=mean(robust_flow(flow),.12+focus)
    core=core+.68*overlap+.97*align+1.15*maskloss+.007*smooth+.4*trust
    return core,[pixel,raw,texture,power,identity,overlap,align,maskloss]
def robust_flow(u):
    return (u-F.avg_pool2d(u,3,1,1)).abs()+.055*u.abs()
def run(tag,mode,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(8907);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    response=pickup()
    net=Trail(mode).cuda().to(memory_format=torch.channels_last)
    warm=torch.load(root/'exposureLearndisturbed_2600.pt',weights_only=False,map_location='cpu')
    assert set(warm['keys'])==set(map(key,rows('fit')))
    state=net.load_state_dict(warm['model'],strict=False)
    groups=('early.','previous.','match.','accumulate.','learn.','readout.')
    assert not state.unexpected_keys and all(name.startswith(groups) for name in state.missing_keys)
    for name,param in net.named_parameters():
        if not name.startswith(groups):param.requires_grad_(False)
    old=[h for n,h in net.named_children() if not n.startswith(tuple(k[:-1]for k in groups))]
    for h in old:h.eval()
    net.mode='context'
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00034,weight_decay=.0006,fused=True)
    ds=load(probe)
    trajectories=fit_observations(ds);splat=points('pointFine_14600')
    canvas=load_canvas('litArmatlas_4200').eval().requires_grad_(False)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.00028*scale
        opt.zero_grad(set_to_none=True)
        data,target,indices=paired_images(ds,batch,net.stamps)
        judge=canvas,splat,trajectories,indices,ds[0][2][indices[:,0]],response,mode
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=objective(net,judge,teacher,data,target,.075*min(1.,i/380.))
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.8,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%300==0:
            print('it',i,'loss',round(float(loss.detach()),5),[round(float(v.detach()),5)for v in log],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i in (steps//2,steps) and (not probe or i==steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode='context',transfer=mode,keys=ds[-1],model=ema.state_dict(),step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

