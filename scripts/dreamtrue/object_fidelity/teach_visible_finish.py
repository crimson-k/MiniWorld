"""Recover details on the visible part of a moving object, down to small decals.
Training split only. No benchmark weights or metric calls. All visibility samples
come from the loss branch. The architecture and the final video writer are unchanged.
"""
from teach_surface_associations import *
def zoom(x,g,region,pair=False):
    # Two nested crops. Stochastic apertures cover narrow regions and enough context
    # to learn the fingers. The same optical and cropping choices apply to each pair.
    n,_,h,w=region.shape
    draw=torch.rand(n//2,6,device=x.device).repeat(2,1)
    def stats(m):
        u=torch.arange(m.shape[1],device=x.device,dtype=torch.float32)
        p=m/m.sum(1).clamp_min(1.)[:,None]
        mean=(p*u).sum(1); spread=(p*(u-mean[:,None]).square()).sum(1).sqrt()
        return torch.where(m.sum(1)>8,mean,m.new_full(mean.shape,len(u)/2)),spread.clamp_min(3.)
    cx,sx=stats(region[:,0].float().sum(1))
    cy,sy=stats(region[:,0].float().sum(2))
    more=torch.maximum(sx,sy)
    natural=(3.3+2.6*draw[:,0])*more
    scale=torch.where(draw[:,5]<.23,more*(5.7+2.9*draw[:,0]),natural)
    scale=scale.clamp(22.,156.)
    dx=.25*(draw[:,1:2]-.5)
    dy=.25*(draw[:,2:3]-.5)
    # Portrait and wide patches are equally admissible, in both x and y.
    shape=(draw[:,3]-.5)*.54
    def axis(sz,center,delta,radius):
        a=(torch.arange(sz,device=x.device)+.5)/sz-.5
        return center[:,None]+radius[:,None]*(a[None]+delta)
    u=(axis(224,cx,dx,scale*torch.exp(shape))+.5)*2./w-1.
    v=(axis(224,cy,dy,scale*torch.exp(-shape))+.5)*2./h-1.
    grid=torch.stack(torch.broadcast_tensors(u[:,None,:],v[:,:,None]),3)
    return F.grid_sample(torch.cat([x,g,region],1),grid,padding_mode='border',align_corners=False).split((3,3,1),1)
def spectrum(z,gt,mask):
    # Local Fourier amplitude is relatively robust to subpixel phase, unlike RGB.
    # Compare phase only for bands with non-negligible signal in GT.
    def patches(v):
        lum=.114*v[:,0:1]+.587*v[:,1:2]+.299*v[:,2:3]
        return torch.cat([lum,v[:,2:3]-lum,v[:,0:1]-lum],1).unfold(2,16,8).unfold(3,16,8)
    w=torch.hann_window(16,device=z.device)
    window=w[:,None]*w[None]
    energy=F.avg_pool2d(mask,16,8)[:,:,:,:,None,None]
    def fft(v):
        s=patches(v)
        return torch.fft.rfft2(((s-s.mean((-1,-2),keepdim=True))*window).contiguous(),norm='ortho')
    a,b=fft(z.float()),fft(gt.float().detach())
    da,db=a.abs(),b.abs()
    component=(a-b).abs()
    return ((norm(da-db)+.22*component)*energy).sum()/(energy.sum()*432.).clamp_min(1.)
def semantics(teacher,x,gt,full,style):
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
    gram=err.clone();across=err.clone()
    dyn=rec.new_zeros(())
    for i,j in zip(r,p):
        d=i-j
        if style!='baseline':
            # Structure within one view and covariation of patches as the object turns.
            def same(q):return q@q.transpose(-2,-1)
            def temporal(q):
                a,b=q.chunk(2);return a@b.transpose(-2,-1)
            with torch.autocast('cuda',enabled=False):
                def patchloss(delta,a,b):
                    area=(a[:,:,None]*b[:,None,:]).sqrt()
                    return ((torch.sqrt(delta.square()+.00025)-.015811)*area).sum()/area.sum().clamp_min(1.)
                gram=gram+patchloss(same(j)-same(i),w,w)
                if style=='sequence':
                    across=across+patchloss(temporal(j)-temporal(i),*w.chunk(2))
        err=err+((d**2).sum(-1)*w).sum()/w.sum()
        left,right=d.chunk(2)
        shared=torch.minimum(*w.chunk(2))
        dyn=dyn+((left-right).square().sum(-1)*shared).sum()/shared.sum()
    # Render whole appearance and agree with the actual *change* of a feature over time.
    semantic_loss=F.smooth_l1_loss(t,s,beta=.25)
    a,b=(t-s).chunk(2)
    change=F.smooth_l1_loss(a,b,beta=.35)
    return .25*err,.25*dyn,semantic_loss,change,.25*gram,.25*across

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
    region=torch.where((vis.sum((2,3),keepdim=True)>70.),.85*vis+.15*full,full)
    appearance,velocity,identity,change,gram,across=semantics(teacher,seen,gt,region,net.strategy)
    core=14.*pixel+6.*raw+4.*pair+3.*texture+11.*power+26.*fit+26.*aim
    core=core+1.45*appearance+.62*velocity+1.9*identity+.81*change+6.5*gram+4.1*across
    if net.strategy=="spectrum":core=core+31.*spectrum(seen,gt,area)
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
    net=AlignedRadiance("context").cuda().to(memory_format=torch.channels_last)
    network=torch.load(root/'associagram_3200.pt',weights_only=False,map_location='cpu')
    net.load_state_dict(network['model']);net.mode='context';net.strategy=mode
    assert set(network['keys'])==set(map(key,rows('fit')))
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00034,weight_decay=.0006,fused=True)
    ds=load(probe)
    pool=None
    trajectories=fit_observations(ds);splat=points('pointFine_14600')
    canvas=load_canvas('litArmatlas_4200').eval().requires_grad_(False)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.000068*scale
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
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode='context',transfer=mode,keys=ds[-1],parent='associagram_3200',model=ema.state_dict(),step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

