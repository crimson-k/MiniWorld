"""Use the same estimated pose, RGB context and supervision for the direct control and the volume."""
from fuse_texel_volume import *
from fit_texel_canonical import loadset,get_inputs,mean
from patch_feature_teacher import make_teacher
from fit_semantic_appearance import semantic
import torch,time,sys,copy,math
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
    return total,[rgb,cls,direct,identity,details,harmonic,motion,texture]
def run(tag,steps,batch,probe,kind):
    torch.manual_seed(73219)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    teacher=make_teacher()
    tagvol=sys.argv[5]
    volume=read_volume(tagvol,probe)
    model=VolumeFusion(kind).cuda().to(memory_format=torch.channels_last)
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    learnable=lambda m:list(m.parameters())+[a for a in m.buffers()if a.dtype==torch.float]
    left,right=learnable(ema),learnable(model)
    train=loadset(probe)
    optimizer=torch.optim.AdamW(model.parameters(),.00027,fused=True,weight_decay=.001)
    t=time.monotonic()
    for i in range(1,steps+1):
        optimizer.param_groups[0]['lr']=.00024*min(i/120,1.)*(.6+.4*math.cos(i/steps*math.pi))
        optimizer.zero_grad(set_to_none=True)
        inputs,y=get_inputs(train,batch)
        with torch.autocast('cuda',torch.bfloat16):
            patch,flow,origin,pose,source,top=inputs
            with torch.no_grad():evidence=volume(source,top,pose,origin)
            loss,log=fusion_loss(model,teacher,evidence,inputs,y)
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(2./(i+2),.016))
        if i in (1,10,steps)or i%300==0:
            print(i,'loss',round(float(loss.detach()),3),[round(float(s.detach()),5)for s in log],round((time.monotonic()-t)/i,4),'s/step',torch.cuda.max_memory_reserved()//1048576)
        if i==steps or (not probe and i==steps//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as file:
                torch.save(dict(model=ema.state_dict(),kind=kind,volume=tagvol,keys=train[-1]),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,sys.argv[4])

