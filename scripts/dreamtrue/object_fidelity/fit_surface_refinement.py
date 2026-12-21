"""Fit perceptual image alignment using a separate frozen DINO-v1 teacher on training frames only."""
from prepare_surface_labels import train_examples,key,nframes,root as disk
from fit_causal_surface import mean,role,photo
from surface_patches import root
from refine_surface import Align
import math,time,sys,os,copy
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
def cache(probe):
    rows=sorted(train_examples(),key=lambda r:-nframes(r))
    counts=[(nframes(r)+3)//4 for r in rows]
    total=sum(counts)
    x=torch.zeros(total,128,128,23,dtype=torch.uint8,device='cuda')
    t=torch.zeros(total,128,128,5,dtype=torch.int16,device='cuda')
    ref=torch.zeros(len(rows),128,128,5,dtype=torch.uint8,device='cuda')
    gid=torch.zeros(total,dtype=torch.long,device='cuda')
    names=[key(r)for r in rows]
    folder=disk/('patch_trial'if probe else 'patch_fit')
    def load(i):
        with np.load(folder/(names[i]+'.npz'))as f:
            return np.concatenate([f['crops'],f['gt']],3),np.concatenate([f['guess'],f['uv']],3),f['ref'][0]
    n=5 if probe else len(rows)
    p=0;start=time.monotonic()
    with ThreadPoolExecutor(3)as tp:
        queue=[tp.submit(load,i)for i in range(4)]
        for i in range(n):
            a,b,r=queue.pop(0).result()
            if i+4<n:queue.append(tp.submit(load,i+4))
            count=counts[i]
            sl=slice(p,p+count)
            x[sl].copy_(torch.from_numpy(a));t[sl].copy_(torch.from_numpy(b));ref[i].copy_(torch.from_numpy(r))
            gid[sl]=i;p+=count
    print('labels',n,p,total,round(time.monotonic()-start,3),'sec')
    return x,t,ref,gid,p,names
def sample(data,batch):
    x,t,ref,gid,n,_=data
    i=torch.randint(n,(batch,),device='cuda')
    d=x[i].permute(0,3,1,2).float().div_(255.)
    f=ref[gid[i]].permute(0,3,1,2).float().div_(255.)
    c=t[i].permute(0,3,1,2).float()
    return (d[:,:18],f,c[:,:2]/32.),d[:,18:21],d[:,21:],c[:,2:4]/32.,c[:,4:]
def instructor():
    d=Path('/data1/fangxuebin/evaluation/WorldArena/video_quality/models_downloaded/subject_consistency')
    sys.path.insert(0,str(d/'facebookresearch_dino_main'))
    from vision_transformer import vit_base
    m=vit_base(patch_size=16,num_classes=0)
    m.load_state_dict(torch.load(d/'dino_vitbase16_pretrain.pth',map_location='cpu',weights_only=True))
    return m.eval().requires_grad_(False).cuda()
def perceptual(m,im,gt,mask):
    # DINO-v1 patch features at 2 intermediate layers, using neither DINOv2 nor evaluation crops.
    n=min(10,len(im))
    def transform(z):
        return (z[:n,[2,1,0]].clamp(0,1)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
    def run(z):
        f=m.prepare_tokens(z)
        v=[]
        for i,layer in enumerate(m.blocks):
            f=layer(f)
            if i in [3,8]:v.append(F.normalize(f[:,1:].float(),dim=2))
            if i==8:break
        return v
    with torch.no_grad():orig=run(transform(gt))
    view=run(transform(im))
    weight=F.avg_pool2d(mask[:n],16,16).flatten(1)+.02
    return sum((((u-v)**2).sum(2)*weight).sum()/weight.sum()for u,v in zip(orig,view))

def objective(net,model,inps,gt,mask,uv,valid):
    output,(rigid,pos,a,b,ta,tb,trust,paste,w)=net(*inps)
    truth=(uv+.5)/64.-1
    def distance(p):
        proj=F.interpolate(p,(128,128),mode='bilinear',align_corners=False)
        return mean(torch.log1p(((proj-truth)*64).abs()),valid)
    mapping=distance(pos);init=distance(rigid)
    visible=mask[:,:1];full=mask[:,1:]
    correct=lambda p:F.binary_cross_entropy_with_logits(p,F.avg_pool2d(valid,128//p.shape[-1]),reduction='none')
    occ=sum(mean(correct(v),.04+F.avg_pool2d(full,128//v.shape[-1]))for v in [ta,tb,trust])
    weight=F.max_pool2d(full,9,1,4)
    image=photo(output,gt,weight)
    dino=perceptual(model,output,gt,weight)if model else 0.
    before=inps[0][:,10:13]
    good=((role(before-gt)-role(w[:,:3].detach()-gt))*16+.5).clamp(0,1)
    use=mean(F.binary_cross_entropy_with_logits(paste,good,reduction='none'),visible)
    error=mean((output-gt).abs(),visible)
    loss=image+.20*mapping+.09*distance(a)+.12*distance(b)+.08*occ+.06*use+1.55*dino
    return loss,[image,init,mapping,error*255,mean((before-gt).abs(),visible)*255]

def run(tag,steps,batch,probe):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    net=Align().cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00038,weight_decay=.001,fused=True)
    teacher=instructor()
    ds=cache(probe)
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00038*scale
        opt.zero_grad(set_to_none=True)
        args=sample(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=objective(net,teacher,*args)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(loss.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=avg.state_dict(),step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

