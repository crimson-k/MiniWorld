"""All-frame causal reconstruction under natural camera and export degradation.
The recording residual, masks and paired images are loss-only tensors.
Only an independent frozen representation teacher is used, never the benchmark network.
"""
from retrieve_photographs import *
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
    return get(x,idx,stamps),(target,rgb,alpha),group_id
def objective(net,modules,teacher,inputs,labs,gain):
    gt,record,masks=labs
    x,uv,ref,origin,pose,top,tf=inputs
    initial=x[:,0,:3]
    cues=guide(x[:,0],uv,ref,*modules)
    pred,weights,options,amount=net(x[:,0],uv,ref,cues)
    seen=sample_view('record',pred,initial,record)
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
    appearance,velocity,identity,change=semantic(teacher,seen,gt,full)
    # Reveal the best high-frequency source only to the training loss.
    ref_detail=sharp(gt)
    oracle=F.avg_pool2d((options-ref_detail[:,None]).abs().mean(2),5,1,2)
    if net.mode=='self':oracle[:,2:4]+=1.
    if net.mode=='prior':oracle[:,:2]+=1.
    target=(-oracle*128.).softmax(1).detach()
    expected=(options*weights[:,:,None]).sum(1)
    credibility=mean((target*(target.clamp_min(1.e-8).log()-weights.clamp_min(1.e-8).log())).sum(1,True),vis)
    matching=mean(norm(expected-ref_detail),vis)
    core=14.*pixel+6.*raw+4.*pair+3.*texture+11.*power+26.*fit+26.*aim
    core=core+1.45*appearance+.62*velocity+1.9*identity+.81*change
    core=core+.15*credibility+6.*matching
    return core,[pixel,raw,texture,power,identity,credibility,matching,mean(amount,vis)]
def run(tag,mode,steps,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(8907);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=Restorer(mode).cuda().to(memory_format=torch.channels_last)
    net.mode=mode
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    params=lambda n:list(n.parameters())+[v for v in n.buffers()if v.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW(net.parameters(),.00034,weight_decay=.0006,fused=True)
    ds=load(probe)
    lib=global_bank();keys=load_encoder()
    with torch.no_grad():
        initmem=torch.cat([make_bank(keys,q.permute(0,3,1,2).float()/255.)for q in ds[0][3].split(2)])
        print('reference bank',list(initmem.shape),torch.cuda.max_memory_reserved()//1048576)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+3)/120)*(.59+.41*math.cos(i*math.pi/steps))
        opt.param_groups[0]['lr']=.00038*scale
        opt.zero_grad(set_to_none=True)
        data,target,g=paired_images(ds,batch,(0,))
        judge=keys,lib,initmem[g]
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

