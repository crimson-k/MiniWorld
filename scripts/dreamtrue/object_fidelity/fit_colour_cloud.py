"""Learn initial surface depth from TRAIN photographs, camera correspondences and motions.
Training transforms enter only the reprojection objective. No colour or motion comes from an asset.
"""
from colour_cloud import *
from fit_camera_measurement import measurements
from fit_texel_canonical import loadset,mean,root,np,math,sys,copy,time
def triangulate(source,target,uv,match,origin,top,model):
    # Triangulation of corresponding rays, within the fitted dataset only.
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        p,q,r,_=target.split([3,3,9,1],1)
        R=r.reshape(-1,3,3)
        ray0=(uv-model.pi)/358.64218
        ray0=torch.cat([ray0,torch.ones_like(ray0[...,:1])],-1)
        ray1=(model.pixels+origin[:,None,None]-model.pi)/358.64218
        qr=(ray0.flatten(1,2)@R.transpose(1,2)).view_as(ray0)
        d=p-(R@q[:,:,None])[...,0]
        num=ray1*d[:,None,None,2:]-d[:,None,None,:2]
        den=qr[...,:2]-qr[...,2:]*ray1
        strength=den.square().sum(-1,True)
        z=(den*num).sum(-1,True)/strength.clamp_min(.00001)
        residual=(num-den*z).norm(dim=-1,keepdim=True)*358.64218
        delta=z-q[:,None,None,2:]
        valid=(delta.abs()<.14)&(residual<.85)&(strength>.01)
        reliability=chw(valid.float()*(strength*10.).clamp(0,1))*match
        grid=(uv-top[:,None,None]+.5)/64.-1.
    depth=project(source,grid)
    return mean(torch.log1p((depth-chw(delta)).abs()*80),reliability)
def objective(net,train,truth,b):
    x,c,y,u,m,ref,top,flow,index,n,keys=train
    i=torch.randint(n,(b,),device='cuda')
    j=index[i]
    initial=torch.searchsorted(index[:n].contiguous(),j)
    norm=lambda v:chw(v).float()/255.
    rgb0=norm(ref[j]); anchor=top[j]
    code=net.encode(rgb0,anchor,m[i,3:6])
    dz,conf,width,*_=code
    # Known training poses are projectors for the supervision, not estimator inputs.
    with torch.autocast('cuda',enabled=False):
        p=truth[i];q=truth[initial]
        R=p[:,3:].view(-1,3,3)@q[:,3:].view(-1,3,3).transpose(1,2)
        measure=cat(p[:,:3],q[:,:3],R.flatten(1),m[i,15:])
    surfaces,alpha=net.project(code,c[i],measure)
    annotation=u[i].float()
    valid=chw(annotation[...,2:]).clamp(0.,1.)
    sample=annotation[...,:2]/32.
    rgb,vis,full=norm(y[i]).split((3,1,1),1)
    image=surfaces[:,:3]
    # The far side is unknown. Weight target rays confirmed to come from the source view.
    core=valid*.84+vis*.16
    point=mean(torch.log1p((surfaces[:,3:5]-chw(sample)).abs()),valid*alpha.detach())
    photo=mean((image-rgb).abs(),core*alpha.detach())
    shape=mean((alpha-valid).abs(),.02+valid+(1.-full)*.17)
    supported=F.max_pool2d(full,3,1,1)
    fit=mean((alpha*image-vis*rgb).abs(),valid+.08*(1.-supported))
    cover=mean((1.-alpha).square(),valid)
    outside=mean(alpha*(1.-supported),.03+F.max_pool2d(full,17,1,8))
    norm=(gradients(image)-gradients(rgb)).abs()
    detail=mean(norm,valid*(-F.max_pool2d(-vis,3,1,1)))
    derivatives=mean((gradients(dz)*40).abs(),conf.detach())
    dept=triangulate(dz,measure,sample,valid,c[i],anchor,net)
    regular=(conf-rgb0[:,4:5]).abs().mean()
    loss=.55*point+4.2*photo+3.*fit+1.1*shape+.65*cover+1.7*outside+2.*detail+.09*derivatives+regular
    if net.mode=='point':loss+=.60*dept
    return loss,[point,photo,cover,outside,detail,dept,width.mean(),regular]
def run(tag,steps,batch,mode,trial):
    torch.manual_seed(48245)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    net=ColourCloud(mode).to(device='cuda',memory_format=torch.channels_last)
    avgnet=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),.0003,weight_decay=.0007,fused=True)
    layers=lambda z:list(z.parameters())+[v for v in z.buffers()if v.dtype==torch.float and v.ndim<2]
    pa,pb=layers(net),layers(avgnet)
    ds=loadset(trial)
    gt=measurements(ds)
    t=time.monotonic()
    for i in range(1,steps+1):
        opt.param_groups[0]['lr']=.00033*min(1.,i/110)*(.56+.44*math.cos(i/steps*math.pi))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            loss,parts=objective(net,ds,gt,batch)
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.7,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(pb,pa,max(.011,2./(i+2)))
        if i in (1,20,steps)or i%400==0:
            print('step',i,'loss',round(float(loss.detach()),4),[round(float(p.detach()),4)for p in parts],'sec/step',round((time.monotonic()-t)/i,4),'peak',torch.cuda.max_memory_reserved()//1048576)
        if i==steps or (not trial and i==steps//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(keys=ds[-1],model=avgnet.state_dict(),mode=mode,step=i),f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],'--probe'in sys.argv)

