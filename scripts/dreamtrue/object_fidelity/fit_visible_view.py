"""Supervise camera-frame object orientation on generated images in the fitting split only."""
from prepare_surface_labels import root as cache,train_examples,read_rows,nframes,key
from read_visible_view import ViewReader,xy
from surface_patches import root
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch,numpy as np,time,sys,copy,math
from torch.nn import functional as F
def cpu_packet(r):
    name=key(r)+'.npz'
    with np.load(cache/'patch_fit'/name)as p,np.load(cache/'observation_fit'/name)as v:
        x=p['crops'];ref=p['ref']
        obs=v['arm'],v['origin'],v['first']
        labels=v['labels']
    return (x,ref,*obs),labels

def load(probe):
    rows=sorted(train_examples(),key=nframes,reverse=True)
    lengths=[(nframes(r)+3)//4 for r in rows]
    number=sum(lengths);args={'dtype':torch.float32,'device':'cuda'}
    img=torch.zeros(number,18,64,64,device='cuda',dtype=torch.float16)
    ref=torch.zeros(len(rows),5,64,64,**args)
    pos=torch.zeros(number,2,**args)
    base=torch.zeros(len(rows),2,**args)
    arm=torch.zeros(number,2,13,**args)
    gt=torch.zeros(number,12,**args)
    t=time.monotonic()
    if probe:rows=rows[:8];lengths=lengths[:8]
    begin=np.cumsum([0]+lengths[:-1])
    with ThreadPoolExecutor(3) as tp:
        q=[tp.submit(cpu_packet,r)for r in rows[:4]]
        for i,r in enumerate(rows):
            (x,f,a,c,b),y=q.pop(0).result()
            if i+4<len(rows):q.append(tp.submit(cpu_packet,rows[i+4]))
            def reduce(z):
                return F.avg_pool2d(torch.from_numpy(z).cuda().permute(0,3,1,2).float()/255,2)
            sl=slice(begin[i],begin[i]+lengths[i])
            img[sl]=reduce(x);ref[i]=reduce(f)[0]
            for arr,k,u in ((pos,sl,c),(base,i,b),(arm,sl,a),(gt,sl,y)):
                arr[k].copy_(torch.from_numpy(u))
    print('examples',len(rows),len(img),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    return img,ref,pos,base,arm,gt,torch.tensor(begin,device='cuda'),torch.tensor(lengths,device='cuda'),[key(r)for r in rows]

def sample(data,k,frames=16):
    images,ref,top,anchor,arm,targets,offset,duration,_=data
    case=torch.randint(len(offset),(k,),device='cuda')
    n=duration[case]
    # Causal windows that end at arbitrary generated views. Observe no future clean images.
    end=(torch.rand(k,device='cuda')*(n-frames+1)).long()+frames-1
    idx=offset[case,None]+end[:,None]-torch.arange(frames-1,-1,-1,device='cuda')
    return (images[idx].float(),ref[case],top[idx],anchor[case],arm[idx]),targets[idx],targets[offset[case],:3]
def objective(answer,y,ref):
    center,R,initial,confidence=answer
    truth=y[...,:3];orient=y[...,3:].view(*y.shape[:2],3,3)
    # Labels guide the treatment of unseen surfaces only during training.
    angle=(R-orient).norm(dim=(-1,-2))*.707
    uv=(xy(center)-xy(truth)).norm(dim=-1)
    dz=(center[...,2]-truth[...,2]).abs()
    pv=(xy(initial)-xy(ref)).norm(dim=-1)
    gap=(initial[:,2]-ref[:,2]).abs()
    estimate=((uv<4.)&(angle<.19)&(dz<.02)).float()
    reg=F.binary_cross_entropy_with_logits(confidence,estimate)
    score=(1.1*torch.log1p(uv)+torch.log1p(80*dz)+1.8*torch.log1p(7*angle)).mean()
    score=score+.45*(torch.log1p(pv)+torch.log1p(80*gap)).mean()+.3*reg
    return score,torch.stack((uv.median(),angle.median()*57.3,dz.median()*1000,estimate.mean(),pv.median()))
def run(tag,count,uses_arm,probe):
    torch.set_num_threads(1);torch.manual_seed(634)
    torch.backends.cudnn.allow_tf32=True
    net=ViewReader(uses_arm).cuda()
    avg=copy.deepcopy(net).eval().requires_grad_(False)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01,fused=True)
    data=load(probe)
    def params(m):return list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float]
    pa,pb=params(avg),params(net)
    start=time.monotonic()
    for i in range(1,count+1):
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00055*min(1,(i+15)/150)*(.15+.85*(1+math.cos(math.pi*i/count))*.5)
        batch,y,base=sample(data,10)
        with torch.autocast('cuda',torch.bfloat16):outputs=net(*batch)
        loss,stats=objective(outputs,y,base)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(pa,pb,max(.01,2/(1+i)))
        if i in (1,50,count)or i%300==0:
            print('iter',i,'loss',round(loss.item(),4),'median px, angle, dz mm, hit, reference',[round(a,3)for a in stats.tolist()],'sec',round((time.monotonic()-start)/i,4),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if i==count or (i==count//2 and not probe):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as fp:torch.save(dict(weights=avg.state_dict(),uses_arm=uses_arm,keys=data[-1]),fp)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--visual-only'not in sys.argv,'--probe'in sys.argv)

