"""Region-specific appearance refinement, with an independent frozen CLIP visual backbone.
The critic and label maps are training-only. All evaluation uses the unchanged PreviewFlow forward path.
"""
from fit_visible_texture import zoom_view
from fit_causal_surface import loadset,sample,root,mean,role
from preview_surface_flow import PreviewFlow
import torch,clip,copy,time,sys,math
from torch import nn
import torch.nn.functional as F

def load_encoder():
    original=clip.load('/data1/fangxuebin/evaluation/WorldArena/video_quality/models_downloaded/aesthetic_quality/ViT-L-14.pt',device='cpu',jit=False)[0].visual
    original.transformer.resblocks=original.transformer.resblocks[:13]
    return original.requires_grad_(False).cuda().eval()

def features(net,im):
    std=im.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
    x=(im[:,[2,1,0]].clamp(0,1)-im.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None])/std
    x=F.interpolate(x,(224,224),mode='bilinear',align_corners=False)
    x=net.conv1(x).flatten(2).transpose(1,2)
    x=torch.cat([net.class_embedding[None,None].expand(len(x),-1,-1),x],1)
    q=net.ln_pre(x+net.positional_embedding[None]).transpose(0,1)
    result=[]
    for i,block in enumerate(net.transformer.resblocks):
        q=block(q)
        if i in (3,7,12):
            patches=q[1:].permute(1,2,0).reshape(len(x),1024,16,16).float()
            # CLIP contains extreme outlier channels. Normalise the hidden activations per token.
            result.append(F.normalize(patches,dim=1)*32.)
    return result
class LocalCritic(nn.Module):
    def __init__(self):
        super().__init__()
        def layer(ci,co,k=1):return nn.utils.spectral_norm(nn.Conv2d(ci,co,k,padding=k//2))
        def branch():return nn.Sequential(layer(1024,128),nn.LeakyReLU(.2),layer(128,64,3),nn.LeakyReLU(.2),layer(64,1))
        self.heads=nn.ModuleList([branch()for _ in range(3)])
    def forward(self,fs):
        return torch.stack([m(x).float()for m,x in zip(self.heads,fs)],dim=0)

def sample_views(y,g,mask):
    yp,gp,b=zoom_view(y[:8],g[:8],mask[:8])
    return yp,gp.detach(),F.avg_pool2d(b.detach(),11,11)+.17

def objective(net,teacher,inputs,target,mask):
    x,ref,cmd,prev=inputs
    tau=x.new_zeros((len(x),1,1,1))
    change,m,_=net(x,ref,cmd,prev,x,tau)
    out=change+x
    focus=F.max_pool2d(mask[:,1:],9,1,4)
    def chroma(rgb):
        lum=(rgb*rgb.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,keepdim=True)
        return lum+F.interpolate(F.avg_pool2d(rgb-lum,2),scale_factor=2,mode='nearest')
    rec=chroma(out)
    error=rec-target
    psnr=torch.log1p(error.square().mean((1,2,3))/.00006).mean()
    colour=mean(error.square(),.04+focus)
    high=mean((error-F.avg_pool2d(error,5,1,2)).abs(),.03+focus)
    seg=mean(F.binary_cross_entropy_with_logits(m,mask,reduction='none'),.025+focus)
    a,b,w=sample_views(rec,chroma(target),mask[:,1:])
    fake=features(teacher,a)
    with torch.no_grad():real=features(teacher,b)
    distortion=sum(mean((f-r).square(),w)for f,r in zip(fake,real))/3.
    base=.37*psnr+35.*colour+3.*high+.19*seg+1.4*distortion
    return base,real,fake,w,[psnr,colour,distortion,high]

def run(tag,steps,batch,mode,probe):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision("high")
    net=PreviewFlow().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'close_detail_1200.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(seed['model'])
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00010,weight_decay=.001,fused=True)
    teacher=load_encoder()
    critic=LocalCritic().cuda()
    copt=torch.optim.AdamW(critic.parameters(),.00035,weight_decay=.01,betas=(0.,.95),fused=True)
    data=loadset(probe)
    if not probe:assert set(data[-1])==set(seed['keys'])
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/70)*(.1+.9*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00010*scale
        inp,y,mask,_=sample(data,batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            base,real,fake,w,log=objective(net,teacher,inp,y,mask)
        if mode=='semantic':
            critic.requires_grad_(True).train()
            copt.zero_grad(set_to_none=True)
            def patch(v):return (v*w).sum()/(w.sum()*3.)
            u,v=critic([torch.cat([a,b.detach()])for a,b in zip(real,fake)]).chunk(2,dim=1)
            d=patch(F.relu(1.-u)+F.relu(1.+v))
            d.backward();nn.utils.clip_grad_norm_(critic.parameters(),3.,error_if_nonfinite=True);copt.step()
            critic.requires_grad_(False).eval()
            adv=-patch(critic(fake))
            log+=[d,adv]
            base=base+.093*min(i/200.,1.)*adv
        base.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(base.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=avg.state_dict(),mode=mode,step=i,keys=data[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],'--probe'in sys.argv)
