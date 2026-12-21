"""All-frame causal reconstruction under natural camera and export degradation.
The recording residual, masks and paired images are loss-only tensors.
Only an independent frozen representation teacher is used, never the benchmark network.
"""
from paired_sensor_fusion import *
from render_aligned_radiance import restore
from neural_point_paint import load as points2
from fit_record_transfer import restore as pickup, chroma
from video_patch_motion import smooth
from moving_prior_inputs import surface,fit_observations
from render_moving_radiance import load as points
from render_lit_robot import restore as load_canvas
from prepare_surface_labels import root as cache
from motion_partitions import split
from rgb_io import key,rows
import numpy as np
from paired_sensor_data import load_pair,get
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
    peer,x,y,keys=ds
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
    return get(peer,x,idx,stamps),(target,rgb,alpha),prev
def objective(net,judge,teacher,inputs,labs,gain):
    gt,record,masks=labs
    u,uv,x,cv,ref,origin,pose,top,tf=inputs
    initial=x[:,0,:3]
    canvas,splat,trace,indices,groups,response,frozen=judge
    with torch.no_grad():
        mem=surface(splat,trace,indices,groups,origin[:,0],ref,top,True)
        left,right=sources(canvas,frozen,u[:,0],x[:,0],uv,cv,mem,ref,origin[:,0],tf[:,0])
    pred,donors,flow,logits,pmask=net(left,right,mem)
    with torch.autocast('cuda',enabled=False):
        org=origin[:,0];lag=origin[:,1]
        old=x[:,1,:3]
        raw=pred.clamp(0.,1.)
        y,std=response(raw,old,org,lag)
        with torch.no_grad():
            forecast,_=response(initial,old,org,lag)
            delta=(record-forecast).clamp(-.060,.060)
            amp=torch.rand(len(pred)//2,1,1,1,device=pred.device).repeat(2,1,1,1)
        seen=y+delta*amp+.36*torch.randn_like(y)*std.detach()
        vis,full=masks.chunk(2,1)
        near=F.max_pool2d(full,9,1,4)
        area=.07+near+.50*vis
        err=seen-gt
        sample=(donors.detach()-gt[:,None]).abs().mean(2)
        likelihood=(-smooth(sample,5)*29.).softmax(1)
        consistency=mean(-(likelihood*F.log_softmax(logits,1)).sum(1,True),area)
        shape=F.binary_cross_entropy_with_logits(pmask,masks)
        gradients=mean(norm(err[:,:,1:]-err[:,:,:-1]),area[:,:,1:])+mean(norm(err[:,:,:,1:]-err[:,:,:,:-1]),area[:,:,:,1:])
        bias=mean(norm(err),area);ideal=mean(norm(pred-gt),area)
        movement=mean(norm(err.chunk(2)[1]-err.chunk(2)[0]),torch.maximum(*area.chunk(2)))
        colour=mean(err.square(),area)+mean((pred-gt).square(),area)
        frequency=mean(norm(edge(seen,3)-edge(gt,3))+norm(edge(seen,7)-edge(gt,7)),area)
        f=flow.flatten(1,2)
        deformation=(f-F.avg_pool2d(f,3,1,1)).abs().mean()+.080*f.abs().mean()
    obj,vel,idn,change=semantic(teacher,seen,gt,full)
    total=14*bias+6*ideal+4*movement+3*gradients+11*frequency+26*colour
    total=total+.32*consistency+.8*shape+.050*deformation+1.45*obj+.62*vel+1.9*idn+.81*change
    return total,[bias,ideal,movement,frequency,idn,consistency,deformation]
def run(tag,mode,steps,batch,block,probe):
    torch.set_num_threads(1);torch.manual_seed(8907);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    response=pickup()
    net=TwinDecoder(mode).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00034,weight_decay=.0006,fused=True)
    ds=load_pair(block,probe)
    trajectories=fit_observations(ds[1:]);splat=points2('viewcolourplane_6400')
    backbone=restore('exposureLearndisturbed_5200').eval().requires_grad_(False)
    canvas=load_canvas('litArmatlas_4200').eval().requires_grad_(False)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.00038*scale
        opt.zero_grad(set_to_none=True)
        data,target,indices=paired_images(ds,batch,(0,1))
        judge=canvas,splat,trajectories,indices[:,0],ds[1][2][indices[:,0]],response,backbone
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=objective(net,judge,teacher,data,target,.075*min(1.,i/380.))
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.8,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%300==0:
            print('it',i,'loss',round(float(loss.detach()),5),[round(float(v.detach()),5)for v in log],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i in (steps//2,steps) and (not probe or i==steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode=mode,block=block,keys=ds[-1],model=ema.state_dict(),step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),'--probe'in sys.argv)

