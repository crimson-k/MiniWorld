"""Use the same estimated pose, RGB context and supervision for the direct control and the volume."""
from fuse_texel_volume import *
from fit_texel_canonical import loadset,mean,cache,np
from invert_texel_volume import plane
def calibrated(train,tag):
    codes=[]; q=[]; shift=[]
    for name in train[-1]:
        with np.load(cache/('calibration_'+tag)/(name+'.npz'))as item:
            codes.append(item['latent']);q.append(item['orientation']);shift.append(item['shift'])
    return tuple(torch.tensor(np.array(x),device='cuda',dtype=torch.float)for x in [codes,q,shift])
def get_inputs(ds,batch):
    x,c,y,u,m,f,top,flow,idx,n,keys=ds
    k=torch.randint(n,(batch//2,),device='cuda')
    s=torch.randint(1,4,k.shape,device='cuda')
    p=torch.where((k>=s)&(idx[k]==idx[(k-s).clamp_min(0)]),k-s,k+s)
    assert torch.equal(idx[p],idx[k])
    k=torch.cat([p,k]);j=idx[k];pos=c[k]
    unpack=lambda a:a.permute(0,3,1,2).float()
    norm=lambda a:unpack(a)/255.
    g=norm(y[k])
    item=m[k].clone()
    item[:,:3]+=torch.randn_like(item[:,:3])*.0011
    return j,(norm(x[k]),flow[k].float()/32.,pos,item,norm(f[j]),top[j]),(g[:,:3],g[:,3:],unpack(u[k]))

from patch_feature_teacher import make_teacher
from fit_semantic_appearance import semantic
import torch,time,sys,copy,math
from image_ray_search import MatchSurface as DetailTransport
class SurfaceCritic(nn.Module):
    """Condition on the draft, not on the label, and test texture at two spatial scales."""
    def __init__(self):
        super().__init__()
        sn=nn.utils.spectral_norm
        self.blocks=nn.ModuleList(nn.Sequential(sn(nn.Conv2d(u,v,3,2,1)),nn.LeakyReLU(.2))for u,v in [(9,32),(32,56),(56,96),(96,128)])
        self.head=sn(nn.Conv2d(128,1,3,padding=1))
    def forward(self,x,y):
        a=cat((y-.5)*2.,(x-.5)*2.,gradients(y)*5.)
        layers=[]
        for layer in self.blocks:
            a=layer(a)
            layers.append(a.float())
        return self.head(a).float(),layers
def distill(g,base,real,fg,guide):
    # The discriminator sees both colours and actual fine variations, not the background mask labels.
    context=guide[:,:3]
    raw,smooth=g(context,base)
    true,_=g(context,real)
    weights=F.adaptive_avg_pool2d(fg,raw.shape[-2:])+.03
    cost=mean(F.relu(1.+raw)+F.relu(1.-true),weights)
    return cost
def fidelity(g,base,real,fg,guide):
    context=guide[:,:3]
    raw,smooth=g(context,base)
    with torch.no_grad():_,target=g(context,real)
    cost=-mean(raw,F.adaptive_avg_pool2d(fg,raw.shape[-2:])+.03)
    fm=sum(mean((p-t).abs(),F.adaptive_avg_pool2d(fg,p.shape[-2:])+.03)for p,t in zip(smooth,target))
    return cost,fm
def fusion_loss(net,teacher,evidence,inputs,target):
    gt,mask,xy=target
    visible,full=mask.split(1,1)
    y,seg,warp,col,mix,disp=net(evidence,*inputs)
    area=.015+F.max_pool2d(full,11,1,5)
    edge=F.max_pool2d(visible,5,1,2)+F.max_pool2d(-visible,5,1,2)
    cls=mean(F.binary_cross_entropy_with_logits(seg,mask,reduction='none'),area)
    lum=(y*y.new_tensor([.114,.587,.299])[None,:,None,None]).sum(1,keepdim=True)
    out=lum+F.interpolate(F.avg_pool2d(y-lum,2),scale_factor=2,mode='nearest')
    delta=out-gt
    rgb=mean(delta.abs()+delta.square(),area)
    harmonic=mean(gradients(delta).abs(),area+edge)
    def high(z):
        return (avg(gradients(z).square().mean(1,keepdim=True),7)+.00005).sqrt()
    texture=mean((high(out)-high(gt)).abs(),area)
    direct=mean((col-gt).abs()+.6*gradients(col-gt).abs(),visible)+.075*mean((full-warp[:,3:]).abs(),area)
    geo=mean(chw(disp).abs(),area)
    details,timefeat,identity,motion=semantic(teacher,out,gt,full)
    total=.21*cls+13*rgb+8*harmonic+10*texture+1.35*direct+.05*geo+2.3*details+.45*timefeat+3.9*identity+1.3*motion
    uv,forecast,can=net.diagnostics
    good=xy[:,2:]
    alignment=mean(torch.log1p((chw(uv)-xy[:,:2]/32.).abs()),good)
    illumination=mean((forecast-gt).abs(),good)
    visible_loss=mean(F.binary_cross_entropy_with_logits(can,good,reduction='none'),area)
    total=total+.19*alignment+1.75*illumination+.14*visible_loss
    return total,[rgb,cls,direct,identity,alignment,illumination,visible_loss,texture],out,area
def run(tag,steps,batch,probe,kind):
    torch.manual_seed(73219)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    tagvol=sys.argv[5]
    volume=read_volume(tagvol,probe)
    model=DetailTransport(kind).cuda().to(memory_format=torch.channels_last)
    # Transfer the base fusion net without any data-dependent selection on test clips.
    ss=torch.load(root/'detailCam_1800.pt',map_location='cpu',weights_only=False)
    missing,extra=model.load_state_dict(ss['model'],strict=False)
    assert not extra and all(k.startswith(('correlate.','observation.','low.','find.','recover.'))for k in missing)
    judge=SurfaceCritic().cuda().to(memory_format=torch.channels_last)
    j_opt=torch.optim.AdamW(judge.parameters(),.00011,betas=(.0,.95),weight_decay=.0008,fused=True)
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    learnable=lambda m:list(m.parameters())+[a for a in m.buffers()if a.dtype==torch.float]
    left,right=learnable(ema),learnable(model)
    train=loadset(probe)
    align=sys.argv[6]
    codes=calibrated(train,tagvol)
    assert set(train[-1]) <= set(ss['keys'])
    with np.load(cache/("registered_"+align+".npz"))as r:
        # The memmap contains only predicted poses. Check clip and frame order independently.
        keys=train[-1]
        lookup={name:int(i)for i,name in enumerate(r["keys"])}
        times={i:np.flatnonzero(r['index']==i)for i in set(lookup.values())}
        align_ids=np.concatenate([times[lookup[name]]for name in keys])
        bank=torch.tensor(r['pose'][align_ids],device="cuda")
        assert len(bank)==train[-2]
        group=train[-3][:train[-2]]
        assert all((r['keys'][r["index"][align_ids]]==np.array(keys)[group.cpu().numpy()]))
        assert torch.isfinite(bank).all()
        train[4][:len(bank)].copy_(bank[:,:16])
    optimizer=torch.optim.AdamW(model.parameters(),.00027,fused=True,weight_decay=.001)
    t=time.monotonic()
    for i in range(1,steps+1):
        optimizer.param_groups[0]['lr']=.000118*min(i/120,1.)*(.6+.4*math.cos(i/steps*math.pi))
        optimizer.zero_grad(set_to_none=True)
        ix,inputs,y=get_inputs(train,batch)
        with torch.autocast('cuda',torch.bfloat16):
            patch,flow,origin,pose,source,top=inputs
            with torch.no_grad():
                z,a,u=[v[ix]for v in codes]
                evidence=volume.render(plane(volume,z),z,pose,origin,a,u)
            loss,log,pred,area=fusion_loss(model,teacher,evidence,inputs,y)
            if kind=='critic':
                j_opt.zero_grad(set_to_none=True)
                judge.requires_grad_(True).train()
                disc=distill(judge,pred.detach(),y[0],area,patch)
                disc.backward()
                nn.utils.clip_grad_norm_(judge.parameters(),1.0,error_if_nonfinite=True)
                j_opt.step()
                judge.eval().requires_grad_(False)
                quality,material=fidelity(judge,pred,y[0],area,patch)
                loss+=min(1.,i/500.)*(.048*quality+.68*material)
                log.extend([disc,quality,material])
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(2./(i+2),.016))
        if i in (1,10,steps)or i%300==0:
            print(i,'loss',round(float(loss.detach()),3),[round(float(s.detach()),5)for s in log],round((time.monotonic()-t)/i,4),'s/step',torch.cuda.max_memory_reserved()//1048576)
        if i==steps or (not probe and i==steps//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as file:
                torch.save(dict(model=ema.state_dict(),kind=kind,volume=tagvol,registration=align,keys=train[-1]),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

