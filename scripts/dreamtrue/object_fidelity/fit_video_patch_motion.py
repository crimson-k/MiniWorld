"""All-frame causal reconstruction under natural camera and export degradation.
The recording residual, masks and paired images are loss-only tensors.
Only an independent frozen representation teacher is used, never the benchmark network.
"""
from video_patch_motion import *
from clip_material_buffer import load,examples,root
from fit_semantic_appearance import semantic
from patch_feature_teacher import make_teacher
from fit_causal_surface import mean
from torch.nn.utils.parametrizations import spectral_norm as sn
import sys,math,copy,time
class Judgment(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(sn(nn.Conv2d(13,48,3,padding=1)),nn.LeakyReLU(.18),sn(nn.Conv2d(48,64,4,2,1)),nn.LeakyReLU(.18),
            sn(nn.Conv2d(64,96,4,2,1)),nn.LeakyReLU(.18),sn(nn.Conv2d(96,96,4,2,1)),nn.LeakyReLU(.18),
            sn(nn.Conv2d(96,64,3,1,1)),nn.LeakyReLU(.18),sn(nn.Conv2d(64,1,1)))
    def forward(self,x,bg,mask):
        # Condition temporal plausibility on two adjacent predictions and current appearance.
        l,r=x.chunk(2);prev=torch.cat([l-r,r-l])
        z=cat((x-.5)*2.,(x-smooth(x,5))*7.,prev*3.,bg-.5,mask)
        return self.net(z).float()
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
def objective(net,judge,teacher,inputs,labs,gain):
    gt,record,masks=labs
    initial=inputs[0][:,0,:3]
    pred=net(*inputs)
    seen=sample_view(net.mode,pred,initial,record)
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
    dv=core.new_zeros(())
    if judge is not None:
        critic,opt=judge
        critic.requires_grad_(True).train()
        opt.zero_grad(set_to_none=True)
        p,q=seen.detach().chunk(2);a,b=gt.chunk(2)
        mix=lambda t:torch.cat([t.chunk(2)[0],t.chunk(2)[0],t.chunk(2)[1],t.chunk(2)[1]])
        coef=F.avg_pool2d(area,8,8)
        logits=critic(torch.cat([p,a,q,b]),mix(initial),mix(full))
        f,m,h,l=logits.chunk(4)
        fake,real=torch.cat([f,h]),torch.cat([m,l])
        dloss=mean(F.relu(1.+fake)+F.relu(1.-real),coef)
        dloss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True);opt.step()
        critic.requires_grad_(False).eval()
        dv=-mean(critic(seen,initial,full),coef)
        core=core+gain*dv
    return core,[pixel,raw,texture,power,identity,change,dv]
def run(tag,mode,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(8907);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=LocalDecoder(mode).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00034,weight_decay=.0006,fused=True)
    judge=None
    if mode in ('reality','texture'):
        j=Judgment().cuda().to(memory_format=torch.channels_last)
        judge=j,torch.optim.AdamW(j.parameters(),.00014,betas=(.0,.96),weight_decay=.0005,fused=True)
    ds=load(probe)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.00034*scale
        opt.zero_grad(set_to_none=True)
        data,target=examples(ds,batch,net.stamps)
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=objective(net,judge,teacher,data,target,.075*min(1.,i/380.))
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.8,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2.)))
        if i in (1,10,steps)or i%300==0:
            print('it',i,'loss',round(float(loss.detach()),5),[round(float(v.detach()),5)for v in log],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i in (steps//2,steps) and (not probe or i==steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode=mode,keys=ds[-1],model=ema.state_dict(),step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

