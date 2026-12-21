"""Calibrate a shared neural material field against the 432 masked fitting videos."""
from neural_photo_surface import *
from fit_texel_canonical import cache,root,key,train_examples,mean
from render_training_volumes import unpack
from texel_canonical import gradients
import sys,numpy as np,time,math,copy
from concurrent.futures import ThreadPoolExecutor
def set_up(probe):
    t=time.monotonic()
    u=cache/('measured_training_projections'+('_trial'if probe else '')+'.npz')
    with np.load(u)as z:
        keys=list(map(str,z['keys']))
        labels=z["projection"];index=z["learned_index"]
        poses=z["pose"];origin=z["origin"];counts=z["counts"]
    assert set(keys)<=set(map(key,train_examples()))
    if not probe:assert len(keys)==432
    dst=torch.empty((21412,128,128,11),device='cuda',dtype=torch.uint8)
    def one(k):
        with np.load(cache/'capture_texel_fit'/(k+'.npz'))as z:return z['target']
    with ThreadPoolExecutor(2)as pool:
        futures=[pool.submit(one,k)for k in keys[:3]]
        ptr=0
        for i,k in enumerate(keys):
            data=futures.pop(0).result()
            if i+3<len(keys):futures.append(pool.submit(one,keys[i+3]))
            assert len(data)==counts[i]
            sl=slice(ptr,ptr+len(data))
            dst[sl].copy_(torch.from_numpy(np.concatenate([labels[sl],data],3)))
            ptr+=len(data)
    assert ptr==len(poses)
    print('training views',len(keys),ptr,round(time.monotonic()-t,2))
    z=lambda a:torch.tensor(a,device='cuda',dtype=torch.float)
    return dst,z(poses),z(origin),z(index).long(),ptr,keys
def draw(ds,batch,k):
    frames,labels,corners,index,n,keys=ds
    ids=torch.randint(n,(batch,),device="cuda")
    p=labels[ids,:3];R=labels[ids,3:].reshape(-1,3,3)
    center=uvmap(p)-corners[ids]
    delta=(center-k*.5+(torch.rand_like(center)-.5)*(.8*k)).round().long().clamp_(0,128-k)
    row=torch.arange(k,device='cuda')
    ix=row[None,None,:]+delta[:,0,None,None];iy=row[None,:,None]+delta[:,1,None,None]
    buf=frames[ids[:,None,None],iy,ix]
    coarse=unpack(buf[...,:6])
    xy=torch.stack(torch.broadcast_tensors(ix,iy),1).float()+corners[ids,:,None,None]
    return (coarse,xy,index[ids],p,R),chw(buf[...,6:]).float()/255.
def objective(output,labels):
    image,mask,energy=output
    gt,vis,full=labels.split([3,1,1],1)
    near=F.max_pool2d(full,7,1,3)
    rim=(near+F.max_pool2d(-full,5,1,2)).clamp(0,1)
    w=.04+near+rim
    a=mask.sigmoid()
    shape=mean(F.binary_cross_entropy_with_logits(mask,full,reduction='none'),w)
    err=image-gt
    norm=lambda q:(q.square()+.00006).sqrt()
    photo=mean(norm(err),vis)
    local=1.-F.max_pool2d((full-vis).clamp(0.,1.),5,1,2)
    features=mean(norm(gradients(imgmix(image,a)-imgmix(gt,full))),local*(near+.025))
    edge=mean(norm(gradients(a-full)),w)
    confidence=mean(F.smooth_l1_loss(energy,(err.abs().mean(1,True).detach()+.015).log(),reduction='none'),vis)
    value=1.6*shape+1.2*edge+6.8*photo+5.1*features+.042*confidence
    return value,[photo,shape,features,confidence]
def imgmix(x,a):return .6+a*(x-.6)
def run(tag,steps,batch,probe):
    torch.manual_seed(67003);torch.set_num_threads(1)
    net=NeuralSurface().cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda n:list(n.parameters())+[a for a in n.buffers()if a.dtype==torch.float]
    left,right=params(ema),params(net)
    opt=torch.optim.AdamW([{'params':[v for k,v in net.named_parameters()if k!='lookup']},{'params':[net.lookup]}],.00075,weight_decay=.0004,fused=True)
    ds=set_up(probe)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/145)*(.54+.46*math.cos(i/steps*math.pi))
        opt.param_groups[0]["lr"]=.00064*scale
        opt.param_groups[1]["lr"]=.0043*scale
        opt.zero_grad(set_to_none=True)
        packet,gt=draw(ds,batch,64)
        with torch.autocast("cuda",torch.bfloat16):value,log=objective(net(*packet),gt)
        value.backward();nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.015,2./(i+2)))
        if i in (1,10,steps)or i%500==0:print(i,round(float(value.detach()),4),[round(float(q.detach()),5)for q in log],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if (i==steps//2 and not probe)or i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(model=ema.state_dict(),keys=ds[-1],prior='softPhotos'),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

