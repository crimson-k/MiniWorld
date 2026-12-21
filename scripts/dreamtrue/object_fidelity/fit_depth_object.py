"""Learn per-ray object surface geometry and texture transport on training trajectories."""
from depth_object import MaterialPoints,torch,nn,F
from fit_causal_surface import mean,root
from prepare_surface_labels import train_examples,nframes,key,root as cache
from patch_feature_teacher import make_teacher,compare
from concurrent.futures import ThreadPoolExecutor
import sys,time,copy,math,numpy as np
def loadset(probe):
    directory=cache/('surfaceobs_trial'if probe else 'surfaceobs_fit')
    pool=sorted(train_examples(),key=nframes,reverse=True)
    keys=list(map(key,pool))
    n=sum((nframes(r)+3)//4 for r in pool)
    def zeros(*s,t=torch.float):return torch.zeros(*s,dtype=t,device='cuda')
    x=zeros(n,128,128,18,t=torch.uint8); y=zeros(n,128,128,5,t=torch.uint8)
    c=zeros(n,2);m=zeros(n,16);idx=zeros(n,t=torch.long)
    u=zeros(n,128,128,3,t=torch.int16)
    f=zeros(len(keys),128,128,5,t=torch.uint8)
    top=zeros(len(keys),2);hull=zeros(len(keys),128,128,3)
    def read(i):
        with np.load(directory/(keys[i]+'.npz'))as z:
            values=tuple(z[k]for k in ('images','origin','target','uv','pose','first','top'))
        return values+(np.load(cache/'rayfit'/(keys[i]+'.npy')),)
    valid=[i for i,k in enumerate(keys)if (directory/(k+'.npz')).exists()]
    assert len(valid)>=3 and (probe or len(valid)==432)
    t=time.monotonic();q=0
    with ThreadPoolExecutor(3)as p:
        todo=[p.submit(read,j)for j in valid[:4]]
        for i,j in enumerate(valid):
            arr=todo.pop(0).result()
            if i+4<len(valid):todo.append(p.submit(read,valid[i+4]))
            size=len(arr[0]);s=slice(q,q+size)
            for v,w in zip([x[s],c[s],y[s],u[s],m[s],f[j:j+1],top[j],hull[j]],arr):
                v.copy_(torch.from_numpy(w))
            idx[s]=j;q+=size
    print('cached',len(valid),q,n,round(time.monotonic()-t,2))
    return x,c,y,u,m,f,top,hull,idx,q,[keys[i]for i in valid]
def get_inputs(ds,batch):
    x,c,y,u,m,f,top,hull,idx,n,keys=ds
    k=torch.randint(n,(batch//2,),device='cuda')
    s=torch.randint(1,4,k.shape,device='cuda')
    p=torch.where((k>=s)&(idx[k]==idx[(k-s).clamp_min(0)]),k-s,k+s)
    assert torch.equal(idx[p],idx[k])
    k=torch.cat([p,k]);j=idx[k];pos=c[k]
    unpack=lambda a:a.permute(0,3,1,2).float()
    norm=lambda a:unpack(a)/255.
    g=norm(y[k])
    item=m[k].clone()
    item[:,:3]+=torch.randn_like(item[:,:3])*.0016
    return (norm(x[k]),norm(f[j]),top[j],item,pos),(g[:,:3],g[:,3:],unpack(u[k]),unpack(hull[j]))
def compute(net,ins,labels,teacher):
    gt,mask,links,hull=labels
    vis,amodal=mask.split(1,1)
    crop,ref,top,pose,origin=ins
    frame,logit,uv,shell,coverage,gate,delta,_=net(*ins)
    near=F.max_pool2d(amodal,9,1,4)
    visible=links[:,2:]
    label_uv=links[:,:2]/32.-top[:,:,None,None]
    depth=mean(torch.log1p((shell-hull[:,:2]).abs()*140.),hull[:,2:])
    def fit(a,b):return mean((a-b).abs(),near+.035)
    silhouette=fit(smooth(coverage),smooth(amodal))
    seg=mean(F.binary_cross_entropy_with_logits(logit,mask,reduction='none'),.035+near)
    transfer=mean(torch.log1p((64.*(uv+1.)-.5-label_uv).abs()),visible)
    conf=mean((gate-visible*.72).abs(),near)
    err=frame-gt
    diff=err[:,:,1:]-err[:,:,:-1]
    pix=mean(err.square(),.044+near)
    edge=mean(diff.abs(),.03+near[:,:,1:])+mean((err[:,:,:,1:]-err[:,:,:,:-1]).abs(),.03+near[:,:,:,1:])
    intensity=lambda a:torch.sqrt(F.avg_pool2d((a-smooth(a)).square().mean(1,True),7,2,3)+.000025)
    contrast=mean((intensity(gt)-intensity(frame)).abs(),F.avg_pool2d(.03+near,7,2,3))
    # Auxiliary DINO-small patch features. Only train RGBs and independently sampled views are used.
    img,diff_time=compare(teacher,frame,gt,amodal,True)
    l=.16*depth+.38*silhouette+.28*seg+.13*transfer+.12*conf+.002*mean(delta.abs(),near)
    l=l+58.*pix+3.6*edge+10.*contrast+3.*img+.87*diff_time
    return l,[pix,edge,transfer,silhouette,depth,seg,contrast,img]
def smooth(x):return F.avg_pool2d(x,5,1,2,count_include_pad=False)
def run(tid,count,batch,probe,volume):
    torch.manual_seed(6027)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    net=MaterialPoints(volume).cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda x:list(x.parameters())+[k for k in x.buffers()if k.dtype==torch.float]
    a,b=params(avg),params(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.003,fused=True)
    teacher=make_teacher();ds=loadset(probe);t=time.monotonic()
    for j in range(1,count+1):
        opt.param_groups[0]['lr']=.00032*min(1.,(j+3)/160.)*(.15+.85*(math.cos(j*math.pi/count)+1.)*.5)
        opt.zero_grad(set_to_none=True)
        obs,targets=get_inputs(ds,batch)
        with torch.autocast('cuda',torch.bfloat16):
            loss,values=compute(net,obs,targets,teacher)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.015,2./(j+2)))
        if j in (1,20,count)or j%250==0:print('it',j,round(loss.item(),4),[round(v.item(),5)for v in values],'sec/it',round((time.monotonic()-t)/j,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if j==count or (j==count//2 and not probe):
            with (root/(tid+'_'+str(j)+'.pt')).open('xb')as file:
                torch.save(dict(weights=avg.state_dict(),keys=ds[-1],volume=volume,step=j),file)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv,'--plane'not in sys.argv)

