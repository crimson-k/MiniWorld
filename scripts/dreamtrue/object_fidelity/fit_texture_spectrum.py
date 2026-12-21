"""Fit an RGB refinement bridge from generated MiniWorld previews. A separate frozen DINO-v1 supervises training images."""
from preview_surface_flow import PreviewFlow
from fit_causal_surface import loadset,sample,root,mean,role
from fit_surface_refinement import instructor,perceptual
import time,math,torch,sys,copy
from torch import nn
from torch.nn import functional as F

def zoom_view(y,gt,mask):
    """Train-only crop at random scales. The inference graph receives neither the region nor the target."""
    n,c,h,w=mask.shape
    def stats(wts):
        grid=torch.arange(wts.shape[1],device=y.device,dtype=torch.float)[None]
        tot=wts.sum(1,keepdim=True)
        p=wts/tot.clamp_min(1.)
        mu=(p*grid).sum(1)
        sigma=(p*(grid-mu[:,None])**2).sum(1).sqrt()
        side=(sigma*3.5).clamp_min(18.)
        return torch.where(tot[:,0]>8,mu,mu.new_full(mu.shape,wts.shape[1]/2)),side
    cx,sx=stats(mask[:,0].sum(1))
    cy,sy=stats(mask[:,0].sum(2))
    z=torch.rand(n,4,device=y.device)
    side=(torch.maximum(sx,sy)*(1.1+1.4*z[:,0])).clamp(36.,160.)
    u=(torch.arange(176,device=y.device,dtype=torch.float)+.5)/176.-.5
    px=(cx[:,None]+side[:,None]*(u[None]+(z[:,1:2]-.5)*.24)+.5)*2./w-1.
    py=(cy[:,None]+side[:,None]*(u[None]+(z[:,2:3]-.5)*.24)+.5)*2./h-1.
    grid=torch.stack(torch.broadcast_tensors(px[:,None,:],py[:,:,None]),3)
    return F.grid_sample(torch.cat([y,gt,mask],1),grid,align_corners=False,padding_mode='border').split([3,3,1],1)

def fft_texture(m,y,gt,box,kind):
    # The independent DINO v1 is a frozen *training* feature extractor. It is never called in the inference graph.
    im,g,mask=zoom_view(y[:10],gt[:10],box[:10])
    def features(x):
        z=m.prepare_tokens((x[:,[2,1,0]].clamp(0,1)-x.new_tensor([.485,.456,.406])[None,:,None,None])/.225)
        layers=[]
        for i,block in enumerate(m.blocks):
            z=block(z)
            if i in (2,6,10):
                layers.append(F.normalize(z[:,1:].float(),dim=-1))
            if i==10:break
        return layers
    with torch.no_grad():targets=features(g)
    predicted=features(im)
    def dists(a,b):
        # Spectral distance compares distributions in each example, not individual offset pixels.
        v=torch.cat([a,b],0)
        with torch.autocast('cuda',enabled=False):
            v=v.float().view(-1,11,11,v.shape[-1])
            coeff=torch.fft.fft2(v,dim=(1,2),norm='ortho').flatten(1,2)
            amp=coeff.abs()
            phase=coeff/(amp+.0005)
            def sliced(x):
                r=F.normalize(torch.randn(x.size(2),96,device=x.device),dim=0)
                y,z=(x@r).sort(1).values.chunk(2,0)
                return (y-z).abs().mean()
            f=sliced(amp)*28.+.09*(sliced(phase.imag)+sliced(phase.real))
        return f
    sem=sum((p-t).square().sum(-1).mean()for p,t in zip(predicted,targets))/3.
    spectral=sum(dists(p,t)for p,t in zip(predicted,targets))/3.
    if kind=='position':return 2.4*sem
    if kind=='distribution':return .35*sem+3.*spectral
    raise ValueError(kind)

def bridge(net,teacher,mode,inp,gt,masks):
    x,ref,cmd,prev=inp
    tau=torch.rand((len(x),1,1,1),device=x.device)
    if mode in ('position','distribution'):tau*=0.
    else:tau=torch.where(tau>.34,(tau-.34)/.66,0.)
    # The interpolation and target are training data only. Sampling always starts at the real prediction.
    goal=gt-x
    view=x+tau*goal
    view=view+torch.randn_like(view)*.008*(4.*tau*(1.-tau)).sqrt()
    step,logit,gate=net(x,ref,cmd,prev,view,tau)
    rec=x+step
    visible,full=masks.split(1,1)
    area=F.max_pool2d(full,9,1,4)
    gray=(rec*rec.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,keepdim=True)
    y=gray+F.interpolate(F.avg_pool2d(rec-gray,2),scale_factor=2,mode='nearest')
    label=F.binary_cross_entropy_with_logits(logit,masks,reduction='none')
    seg=mean(label,.025+area)
    rgb=y-gt
    # Weight the matching error by the full object region only inside the training objective.
    global_error=torch.log1p(rgb.square().mean((1,2,3))/.00006).mean()
    velocity=mean((step-goal).square(),.045+area)
    tex=mean((rgb[:,:,1:]-rgb[:,:,:-1]).abs(),.025+area[:,:,1:])+mean((rgb[:,:,:,1:]-rgb[:,:,:,:-1]).abs(),.025+area[:,:,:,1:])
    wave=mean((rgb-F.avg_pool2d(rgb,5,1,2)).abs(),.025+area)
    appearance=fft_texture(teacher,y,gt,full,mode)
    loss=.32*global_error+42*velocity+1.0*tex+1.5*wave+.23*seg+.85*appearance
    return loss,[global_error,velocity,tex,seg,appearance]

def run(tag,steps,batch,probe,mode):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=instructor() if mode!='simple' else None
    net=PreviewFlow().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'close_detail_1200.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(seed['model'])
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00012,weight_decay=.001,fused=True)
    ds=loadset(probe)
    if not probe:assert set(ds[-1])==set(seed['keys'])
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00012*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=sample(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=bridge(net,teacher,mode,inp,labeled,masks)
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
