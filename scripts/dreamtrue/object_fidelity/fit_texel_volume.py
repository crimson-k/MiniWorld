"""Learn an appearance field from 432 RGB episodes. The real training poses appear only in the loss."""
from texel_volume import CameraVolume,torch,nn,F,cat,chw
from fit_texel_canonical import loadset,get_inputs,root,mean
from scipy.spatial.transform import Rotation
from common import S,E
import sys,numpy as np,time,copy,math
def supervision(train):
    # Single observation (t=0) physical targets; never pass them to the forward method.
    a=[];p=[]
    for k in train[-1]:
        with np.load(S/'gt'/(k+'.npz'))as data:v=data['pose'][0]
        a.append(E[:,:3]@Rotation.from_quat(v[[4,5,6,3]]).as_matrix())
        p.append(E[:,:3]@v[:3]+E[:,3])
    return tuple(torch.tensor(np.stack(x),dtype=torch.float,device='cuda')for x in (a,p))
def pair(ds,labels,batch):
    x,c,y,u,m,ref,top,flow,index,n,keys=ds
    i=torch.randint(n,(batch,),device='cuda')
    j=index[i]
    norm=lambda x:chw(x).float()/255.
    return (norm(ref[j]),top[j],m[i],c[i]),(norm(y[i]),labels[0][j],labels[1][j])
def terms(out,gt):
    img,s,features,d,q,p,code=out
    target,orientation,ctr=gt
    rgb,visible,full=target.split([3,1,1],1)
    prob=s.sigmoid()
    dice=1.-((2.*prob*full).sum((1,2,3))+.2)/((prob+full).sum((1,2,3))+.2)
    edge=(F.max_pool2d(full,9,1,4)+F.max_pool2d(-full,9,1,4))
    e=F.binary_cross_entropy_with_logits(s,full,reduction='none')
    cls=mean(e,.025+.2*full+edge)
    rgb_loss=mean((img-rgb).abs(),visible)
    light=mean((img-F.avg_pool2d(img,5,1,2)-rgb+F.avg_pool2d(rgb,5,1,2)).abs(),-F.max_pool2d(-visible,3,1,1))
    axis=F.smooth_l1_loss(q,orientation,beta=.08)
    center=F.smooth_l1_loss((p-ctr)*125.,torch.zeros_like(p),beta=.3)
    l1=.003*code.abs().mean()+.0005*features.abs().mean()
    total=1.25*dice.mean()+cls*1.1+rgb_loss*4.7+light*3.+axis*1.6+center*.27+l1
    return total,[dice.mean(),cls,rgb_loss,light,axis,center]
def run(tag,n,b,probe):
    torch.manual_seed(7428);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    train=loadset(probe)
    labels=supervision(train)
    model=CameraVolume().cuda().to(memory_format=torch.channels_last)
    copycat=copy.deepcopy(model).eval().requires_grad_(False)
    selector=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    left,right=selector(copycat),selector(model)
    planes=[model.planes,model.base]
    rest=[q for q in model.parameters() if all(q is not plane for plane in planes)]
    optimizer=torch.optim.AdamW([{'params':rest},{'params':planes}],.00032,fused=True,weight_decay=.001)
    start=time.monotonic()
    for i in range(1,n+1):
        val=min(1.,i/120)*(.6+.4*math.cos(i*math.pi/n))
        optimizer.param_groups[0]['lr']=.00032*val
        optimizer.param_groups[1]['lr']=.0032*val
        optimizer.zero_grad(set_to_none=True)
        data,gt=pair(train,labels,b)
        with torch.autocast('cuda',torch.bfloat16):
            out=model(*data,influence=min(.12,max(.0,(i-300)/5000.)))
            objective,track=terms(out,gt)
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(left,right,max(.012,2./(i+2)))
        if i in (1,10,n)or i%400==0:
            print(i,'loss',round(float(objective.detach()),4),[round(float(x.detach()),5)for x in track],round((time.monotonic()-start)/i,4),'s/step',torch.cuda.max_memory_reserved()//1048576)
        if i==n or (not probe and i==n//2):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as file:torch.save(dict(model=copycat.state_dict(),keys=train[-1]),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

