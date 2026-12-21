"""Supervision only on training pairs. Fit neural material and foreground shader."""
from deferred_light import *
from fit_texel_canonical import root,loadset,mean,cache
from fit_pose_correspondences import observations
from render_training_volumes import unpack,path
from fit_semantic_appearance import semantic
from patch_feature_teacher import make_teacher
import sys,time,math,copy,numpy as np
def prepare(tag,probe):
    ds=loadset(probe)
    route,loc,basis,err,arm=observations(ds,'softPhotos')
    vol=torch.zeros(len(ds[0]),128,128,6,device='cuda',dtype=torch.uint8)
    p=torch.zeros(len(ds[0]),17,device='cuda',dtype=torch.float)
    with np.load(path(tag,False,2))as f:
        index=f['index'];names=f['keys'];est=f['pose'];draw=f['volume']
    n=ds[-2];ix=ds[-3][:n].cpu().numpy()
    order=[];sample=[]
    for j,name in enumerate(ds[-1]):
        l=np.where(ix==j)[0];k=np.where(index==list(names).index(name))[0]
        assert len(k)==len(l)
        order.extend(k);sample.extend(l)
    assert np.array_equal(np.array(sample),np.arange(n))
    for t in range(0,n,480):
        sl=slice(t,t+480)
        sel=np.asarray(order[sl])
        p[t:t+len(sel)].copy_(torch.from_numpy(est[sel]))
        vol[t:t+len(sel)].copy_(torch.from_numpy(draw[sel]))
    assert torch.isfinite(p).all()
    return ds,(route,loc,basis,err,p,vol)
def draw_inputs(ds,aux,batch):
    x,c,y,u,m,f,top,flow,idx,n,keys=ds
    k=torch.randint(n,(batch//2,),device='cuda')
    s=torch.randint(1,5,k.shape,device='cuda')
    earlier=torch.where((k>=s)&(idx[k]==idx[(k-s).clamp_min(0)]),k-s,k+s)
    k=torch.cat([earlier,k]);g=idx[k]
    route,loc,basis,err,p,vol=aux
    norm=lambda z:chw(z).float()/255.
    gt=norm(y[k])
    # Mild subpixel perturbation keeps supervision tolerant of uncertainty in the predicted motion.
    item=p[k].clone()
    item[:,:3]+=torch.randn_like(item[:,:3])*.0006
    inputs=norm(x[k]),flow[k].float()/32.,c[k],item,norm(f[g]),top[g],unpack(vol[k]),route[g],basis[g],err[g]
    return inputs,(gt[:,:3],gt[:,3:],chw(u[k]).float())
def texture_loss(net,teacher,inputs,labels):
    gt,masks,xy=labels
    img,logit,uv,donor,synth,field,copy,paint=net(*inputs)
    vis,full=masks.chunk(2,1)
    area=.03+F.max_pool2d(full,13,1,6)
    valid=xy[:,2:].clamp(0.,1.)
    visible=inputs[6][:,3:4]*vis
    endpoint=mean(((chw(uv)+inputs[5][:,:,None,None])-xy[:,:2]/32.).abs().log1p(),valid)
    seg=mean(F.binary_cross_entropy_with_logits(logit,masks,reduction='none'),area)
    photo=mean((synth-gt).abs(),area)+mean((donor-gt).abs(),valid)+.68*mean((field-gt).abs(),visible)
    # Supervise chroma, brightness and temporal differences with separate observed targets.
    bright=(img*img.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,True)
    out=bright+F.interpolate(F.avg_pool2d(img-bright,2),scale_factor=2,mode='nearest')
    e=out-gt
    rgb=mean(e.abs()+.25*e.square(),area)
    detail=mean(gradients(e).abs(),area)
    temporal=mean((e[:len(e)//2]-e[len(e)//2:]).abs(),torch.maximum(*area.chunk(2)))
    def bands(x):
        lum=(x*x.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,True)
        residual=cat(lum-avg(lum,3),lum-avg(lum,7))
        return torch.sqrt(avg(residual.square(),7)+.00006)
    contrast=mean((bands(out)-bands(gt)).abs(),area)
    p,dt,identity,variation=semantic(teacher,out,gt,full)
    loss=14.*rgb+1.4*photo+5.*detail+2.5*temporal+9.*contrast+.20*endpoint+.23*seg
    loss+=2.7*p+.52*dt+4.5*identity+1.5*variation
    return loss,[rgb,detail,contrast,identity,endpoint,seg,mean(copy,vis),mean(paint,vis)]
def run(tag,steps,batch,probe,mode):
    torch.manual_seed(61021);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    net=SurfaceMaterial(mode).cuda().to(memory_format=torch.channels_last)
    avgmodel=copy.deepcopy(net).eval().requires_grad_(False)
    parameters=lambda m:list(m.parameters())+[s for s in m.buffers()if s.dtype==torch.float]
    left,right=parameters(avgmodel),parameters(net)
    rest=[p for k,p in net.named_parameters()if k!='grid']
    opt=torch.optim.AdamW([{'params':rest},{'params':[net.grid]}],lr=.0003,fused=True,weight_decay=.001)
    motion='followPhoto_2100'
    ds,aux=prepare(motion,probe)
    t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,i/110)*(.57+.43*math.cos(i/steps*math.pi))
        opt.param_groups[0]['lr']=.00027*scale
        opt.param_groups[1]['lr']=.0035*scale
        opt.zero_grad(set_to_none=True)
        inp,target=draw_inputs(ds,aux,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,parts=texture_loss(net,teacher,inp,target)
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.014,2./(i+2)))
        if i in (1,10,steps)or i%300==0:
            print(i,round(float(loss.detach()),4),[round(float(e.detach()),5)for e in parts],round((time.monotonic()-t)/i,4),torch.cuda.max_memory_reserved()//1048576)
        if (i==steps//2 and not probe)or i==steps:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb') as out:
                torch.save(dict(model=avgmodel.state_dict(),mode=mode,steps=i,pose=motion,keys=ds[-1]),out)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

