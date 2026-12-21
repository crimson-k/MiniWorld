"""Fine-tune the reference resampler on training observations.
The comparison is a continuation of the same parent with no resampling change.
"""
from teach_surface_associations import *
from first_view_kernel import SingleWarp,surface
def objective(net,judge,teacher,inputs,labs,gain):
    gt,record,masks=labs
    x,uv,ref,origin,pose,top,tf=inputs
    initial=x[:,0,:3]
    canvas,splat,trace,indices,groups,response,setting=judge
    with torch.no_grad():
        layer=canvas(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
        aux=surface(splat,trace,indices,groups,origin[:,0],ref,top,True)
        if net.mode!='frequency':
            # Model can train on a damaged view without having to trust it.
            alpha=(torch.rand(len(aux),1,1,1,device=aux.device)>.12).float()
            aux=aux*alpha
    pred,donor,shape,flow,logit,predmask=net(x[:,0],layer,aux,uv,ref)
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
            elif setting=='disturbed':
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
    appearance,velocity,identity,change,gram,across=semantics(teacher,seen,gt,full,net.strategy)
    core=14.*pixel+6.*raw+4.*pair+3.*texture+11.*power+26.*fit+26.*aim
    core=core+1.45*appearance+.62*velocity+1.9*identity+.81*change+6.5*gram+4.1*across
    maskloss=F.binary_cross_entropy_with_logits(predmask,masks)
    quality=(1.-(donor.detach()-gt).abs().mean(1,True)*5.).clamp(0.,1.)*vis
    trust=F.binary_cross_entropy_with_logits(logit,quality)
    overlap=mean((shape-full).abs(),.18+focus)
    align=mean(norm(donor-gt),vis*shape.detach())
    smooth=mean(robust_flow(flow),.12+focus)
    core=core+.68*overlap+.97*align+1.15*maskloss+.007*smooth+.4*trust
    return core,[pixel,raw,texture,power,identity,gram,across,maskloss]
def robust_flow(u):
    return (u-F.avg_pool2d(u,3,1,1)).abs()+.055*u.abs()
def run(tag,mode,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(8907);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    response=pickup()
    net=SingleWarp(mode).cuda().to(memory_format=torch.channels_last)
    network=torch.load(root/'associagram_3200.pt',weights_only=False,map_location='cpu')
    missing,unexpected=net.load_state_dict(network['model'],strict=False)
    assert not unexpected and all(n.startswith('kernel.')for n in missing)
    net.mode='context';net.strategy='gram'
    assert set(network['keys'])==set(map(key,rows('fit')))
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW([{'params':[v for n,v in net.named_parameters() if not n.startswith('kernel.')]},{'params':[v for n,v in net.named_parameters() if n.startswith('kernel.')]}],.0002,weight_decay=.0006,fused=True)
    ds=load(probe)
    pool=None
    trajectories=fit_observations(ds);splat=points('pointFine_14600')
    canvas=load_canvas('litArmatlas_4200').eval().requires_grad_(False)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.000036*scale
        opt.param_groups[1]['lr']=.00032*scale
        opt.zero_grad(set_to_none=True)
        data,target,indices=paired_images(ds,batch,(0,1),pool)
        judge=canvas,splat,trajectories,indices[:,0],ds[0][2][indices[:,0]],response,"disturbed"
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=objective(net,judge,teacher,data,target,.075*min(1.,i/380.))
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.8,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%300==0:
            print('it',i,'loss',round(float(loss.detach()),5),[round(float(v.detach()),5)for v in log],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i in (steps//2,steps) and (not probe or i==steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode='context',transfer='gram',parent='associagram_3200',resample=mode,keys=ds[-1],model=ema.state_dict(),step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

