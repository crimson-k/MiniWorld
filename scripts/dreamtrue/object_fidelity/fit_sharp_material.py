"""Train depth-hypothesis appearance restoration on model outputs and measured training labels only."""
from prepare_surface_labels import train_examples,nframes,key,root as cache
from fit_surface_refinement import instructor,perceptual
from fit_causal_surface import mean,role,photo
from surface_patches import root,batchval
from material_flow import MaterialFlow
from fit_visible_texture import near_loss
from motion_partitions import split
from causal_view_infer import load_model
from read_visible_view import axes
import torch,math,os,sys,time,copy,numpy as np
import torch.nn.functional as F
from torch import nn
from concurrent.futures import ThreadPoolExecutor

@torch.inference_mode()
def orientation(model,x,f,top,base,arm):
    n=len(x)
    with torch.autocast('cuda',torch.bfloat16):
        center,rotation,first,conf=model(F.avg_pool2d(x,2)[None],F.avg_pool2d(f,2),top[None],base,arm[None])
    return torch.cat([top,base.expand(n,-1),center[0],first.expand(n,-1),rotation[0].flatten(1),conf[0,:,None]],1)
def pack(r):
    k=key(r)+'.npz'
    with np.load(cache/'patch_fit'/k)as p,np.load(cache/'observation_fit'/k)as v,np.load(cache/'direct_fit'/k)as d:
        images=p['crops'];f=p['ref']
        features=(np.concatenate([images,d['generated']],-1),f,v['origin'],v['first'],v['arm'])
        labels=p['gt'],p['uv']
    with np.load(cache/'motion_fit'/k)as g:
        assert int(g['fold'])==split(r)
        q=g['pose'][::4].copy()
    return features,labels,q
def loadset(tag,probe):
    start=time.monotonic()
    model=load_model(tag)if tag=='multi_axes_7200' else None
    pool=sorted(train_examples(),key=nframes,reverse=True)
    n=sum((nframes(r)+3)//4 for r in pool)
    X=torch.zeros(n,128,128,26,dtype=torch.uint8,device='cuda')
    uv=torch.zeros(n,128,128,3,dtype=torch.int16,device='cuda')
    anchors=torch.zeros(len(pool),128,128,5,dtype=torch.uint8,device='cuda')
    gid=torch.zeros(n,device='cuda',dtype=torch.long)
    pose=torch.zeros(n,20,device='cuda')
    if probe:pool=pool[:7]
    names=[key(r)for r in pool];p=0
    with ThreadPoolExecutor(3)as worker:
        q=[worker.submit(pack,r)for r in pool[:4]]
        for j,r in enumerate(pool):
            (im,f,c,b,a),(label,target),program=q.pop(0).result()
            if j+4<len(pool):q.append(worker.submit(pack,pool[j+4]))
            sl=slice(p,p+len(im));p+=len(im)
            anchors[j].copy_(torch.from_numpy(f[0]))
            gid[sl]=j
            X[sl].copy_(torch.from_numpy(np.concatenate([im,label],3)))
            uv[sl].copy_(torch.from_numpy(target))
            ct,b0,cmd=[torch.from_numpy(v).float().cuda()for v in (c,b[None],a)]
            if model:pose[sl]=orientation(model,batchval(im[...,:18]),batchval(f),ct,b0,cmd)
            else:pose[sl]=torch.cat([ct,b0.expand(len(ct),-1),torch.from_numpy(program).cuda()],dim=1)
    print('fit cache',len(pool),p,'training views',round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    return X,anchors,gid,pose,uv,p,names

def draw(data,n):
    x,f,gid,pose,target,count,_=data
    idx=torch.randint(count,(n,),device='cuda')
    im=x[idx].permute(0,3,1,2).float()/255.
    ref=f[gid[idx]].permute(0,3,1,2).float()/255.
    meta=pose[idx]
    truth=target[idx].permute(0,3,1,2).float()
    # Perturb camera estimates in training; this reader is less certain on novel views.
    radius=.22*torch.rand(n,1,device=im.device)
    meta[:,4:10]+=im.new_tensor([.007,.007,.012,.003,.003,.008])*torch.randn_like(meta[:,4:10])*radius
    angles=.23*torch.randn((n,6),device=im.device)*radius
    rot=axes(angles+im.new_tensor([1.,0.,0.,0.,1.,0.]))
    meta[:,10:19]=(rot@meta[:,10:19].view(n,3,3)).flatten(1)
    return (im[:,:21],ref,meta),im[:,21:24],im[:,24:],truth

def bandpass(x):
    lum=(x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:3]*.299)
    # Bright and dark texture relative to the local neighbourhood.
    high=lum-F.avg_pool2d(lum,3,1,1,count_include_pad=False)
    mid=lum-F.avg_pool2d(lum,7,1,3,count_include_pad=False)
    dx=F.pad(lum[:,:,:,1:]-lum[:,:,:,:-1],(0,1))
    dy=F.pad(lum[:,:,1:]-lum[:,:,:-1],(0,0,0,1))
    return torch.cat([high,mid,dx,dy],1)
def location_loss(pred,gt,w):
    """Compare 2x2 groups of oriented differences with a 2-pixel alignment allowance."""
    a,b=bandpass(pred),bandpass(gt)
    # Both directions prevent paying for only a few easy repeated patches.
    def find(z):
        return F.unfold(z,kernel_size=2,stride=1,padding=1).view(len(z),16,129,129)[:,:,1:,1:]
    def match(f,g):
        x=F.pixel_unshuffle(f,2)
        # Integer offsets avoid blurring the supervision. No target is used to infer the corrections.
        q=find(g)
        candidate=F.unfold(q,kernel_size=5,stride=2,padding=2).reshape(len(q),16,25,64,64)
        cost=(x[:,:,None]-candidate).abs().mean(1)
        dis=(torch.arange(5,device=q.device).float()-2.).square()
        bias=(dis[None]+dis[:,None]).flatten()[None,:,None,None]
        # The middle candidate has zero screen displacement.
        return (cost+bias*.002).amin(1,keepdim=True)
    align=mean(match(a,b)+match(b,a),F.avg_pool2d(w,2))
    def energy(z):
        return torch.sqrt(F.avg_pool2d(z.square(),9,3,4)+.00005)
    aa,bb=energy(a),energy(b)
    weights=F.avg_pool2d(w,9,3,4)
    contrast=mean((aa-bb).abs()+1.6*F.relu(.975*bb-aa),weights)
    return align,contrast

def supervise(net,teacher,obs,gt,mask,truth):
    direct=obs[0][:,18:21]
    y,(segment,trust,uv,correction,warp,preference,alpha)=net(*obs)
    visible,full=mask.split(1,1)
    project=truth[:,2:]
    target=(truth[:,:2]/32.+.5)/64.-1.
    area=F.max_pool2d(full,9,1,4)
    def binary(p,t,w):return mean(F.binary_cross_entropy_with_logits(p,t,reduction='none'),w+.025)
    better=(.56+12.*(role(direct-gt)-role(warp.detach()-gt))).clamp(0.,1.)
    proposal=binary(segment,mask,area)+binary(trust,project,area)+.35*binary(preference,better,visible)
    e=(uv-target)*64.
    align=mean(torch.log1p(e.abs()),project)
    smooth=correction.diff(dim=2).abs().mean()+correction.diff(dim=3).abs().mean()
    colour=mean(torch.sqrt((warp-gt).square()+.0002),project)
    detail=near_loss(teacher,y,gt,full)
    appearance=photo(y,gt,area)+30.*mean((y-gt).square(),.02+area)
    match,rms=location_loss(y,gt,area+.015)
    shape=mean((F.avg_pool2d(y,5,1,2)-F.avg_pool2d(gt,5,1,2)).abs(),area+.045)
    total=.56*appearance+6.*shape+1.5*detail+.12*align+.14*proposal+.85*colour+.006*smooth+7.*match+18.*rms
    return total,[detail,match,rms,align,mean(alpha,project),mean((direct-gt).abs(),visible),mean((y-gt).abs(),visible)]
def run(tag,steps,batch,probe,mode,pose):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=instructor()
    net=MaterialFlow().cuda().to(memory_format=torch.channels_last)
    seed=torch.load(root/'cmdSurf_2800.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(seed['model'])
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.00015,weight_decay=.001,fused=True)
    ds=loadset(pose,probe)
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.00015*scale
        opt.zero_grad(set_to_none=True)
        inp,labeled,masks,xy=draw(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,log=supervise(net,teacher,inp,labeled,masks,xy)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(la,lb,max(.016,2/(i+2)))
        if i in (1,25)or i%250==0 or i==steps:
            print('it',i,'loss',round(loss.detach().item(),4),[round(z.detach().item(),4)for z in log],'sec/it',round((time.monotonic()-t)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if i in (steps,steps//2)and not(probe and i!=steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=avg.state_dict(),mode=mode,pose=pose,step=i,keys=ds[-1]),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4],sys.argv[5])
