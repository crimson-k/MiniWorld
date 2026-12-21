"""Train depth-hypothesis appearance restoration on model outputs and measured training labels only."""
from prepare_surface_labels import train_examples,nframes,key,root as cache
from fit_surface_refinement import instructor,perceptual
from fit_causal_surface import mean,role,photo
from surface_patches import root,batchval
from layered_camera import Layered
from fit_visible_texture import near_loss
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
    return features,labels
def loadset(tag,probe):
    start=time.monotonic()
    model=load_model(tag)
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
            (im,f,c,b,a),(label,target)=q.pop(0).result()
            if j+4<len(pool):q.append(worker.submit(pack,pool[j+4]))
            sl=slice(p,p+len(im));p+=len(im)
            anchors[j].copy_(torch.from_numpy(f[0]))
            gid[sl]=j
            X[sl].copy_(torch.from_numpy(np.concatenate([im,label],3)))
            uv[sl].copy_(torch.from_numpy(target))
            ct,b0,cmd=[torch.from_numpy(v).float().cuda()for v in (c,b[None],a)]
            pose[sl]=orientation(model,batchval(im[...,:18]),batchval(f),ct,b0,cmd)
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
    radius=.45*torch.rand(n,1,device=im.device)
    meta[:,4:10]+=im.new_tensor([.007,.007,.012,.003,.003,.008])*torch.randn_like(meta[:,4:10])*radius
    angles=.23*torch.randn((n,6),device=im.device)*radius
    rot=axes(angles+im.new_tensor([1.,0.,0.,0.,1.,0.]))
    meta[:,10:19]=(rot@meta[:,10:19].view(n,3,3)).flatten(1)
    return (im[:,:21],ref,meta),im[:,21:24],im[:,24:],truth

def supervise(net,teacher,obs,gt,mask,truth):
    im,ref,pose=obs
    y,(first,sil,density,pos,offset,vis,layer,confidence)=net(im,ref,pose)
    direct=im[:,18:21]
    visible,full=mask.split(1,1)
    area=F.max_pool2d(full,7,1,3)
    true_uv=(truth[:,:2]/32.+.5)/64.-1.
    valid=truth[:,2:]
    align=mean(torch.log1p((F.interpolate(pos,size=128,mode='bilinear',align_corners=False)-true_uv).abs()*64),valid)
    def binary(z,t):return mean(F.binary_cross_entropy_with_logits(z,t,reduction='none'),.03+area)
    support=binary(sil,full)+binary(vis,visible)
    opacity=mean((density-F.avg_pool2d(full,4)).abs(),F.avg_pool2d(area,4)+.06)
    variation=offset.diff(dim=2).abs().mean()+offset.diff(dim=3).abs().mean()
    dev=mean(offset.abs(),.04+area)+4.*variation
    model=mean((first-gt).abs(),visible)+mean((layer-gt).abs(),visible)
    pred=photo(y,gt,area)+35.*mean((y-gt).square(),.04+area)
    # Compare the foreground on the visible part; exclude occluders from texture supervision.
    views=visible*layer+(1-visible)*gt
    texture=near_loss(teacher,torch.cat([y[:5],views[5:10]]),gt[:10],full[:10])
    edge=mean(((views[:,:,1:]-views[:,:,:-1])-(gt[:,:,1:]-gt[:,:,:-1])).abs(),visible[:,:,1:])
    loss=pred+3.*texture+6.*model+.3*support+1.*opacity+.04*align+.007*dev+1.5*edge
    return loss,[pred,texture,model,align,support,opacity,dev]
def run(tag,steps,batch,probe,mode,pose):
    torch.manual_seed(773)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    teacher=instructor()
    net=Layered().cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.0004,weight_decay=.001,fused=True)
    ds=loadset(pose,probe)
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float]
    la,lb=layers(avg),layers(net)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/90)*(.10+.90*(math.cos(i*math.pi/steps)+1)/2)
        opt.param_groups[0]['lr']=.0004*scale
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
