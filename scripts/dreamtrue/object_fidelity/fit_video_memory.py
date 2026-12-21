"""Continuous video training. All loss targets are separate from the causal input fields."""
from video_memory import VideoMemory,nn,torch,F,SIDE,peak
from frame_memory_inputs import root
from prepare_frame_memory import pool,train_examples,key,name,nframes
from fit_causal_surface import mean
from fit_semantic_appearance import semantic,make_teacher
from concurrent.futures import ThreadPoolExecutor
import sys,time,numpy as np,math,copy
def load_dataset(trial,clip):
    rows=sorted(train_examples(),key=nframes,reverse=True)
    keys=list(map(key,rows))
    count=sum(nframes(r)for r in rows)
    view=torch.zeros((count,SIDE,SIDE,18),device='cuda',dtype=torch.uint8)
    motion=torch.zeros((count,SIDE,SIDE,4),device='cuda',dtype=torch.int16)
    labels=torch.zeros((count,SIDE,SIDE,5),device='cuda',dtype=torch.uint8)
    ref=torch.zeros((count,2),device='cuda',dtype=torch.float)
    groups=[]
    def read(i):
        d=pool/('probe'+str(i%2)if trial else 'train')
        p=name(rows[i])
        with np.load(d/'view'/p)as z,np.load(d/'label'/p)as q:
            x=z['view'];flow=z['flow'];o=z['origin']
            target=np.concatenate([q['gt'],q['importance']],3)
        assert len(x)==nframes(rows[i])==len(target)
        return x,flow,o,target
    t=time.monotonic();n=0
    with ThreadPoolExecutor(2)as tp:
        take=4 if trial else len(rows)
        processing=[tp.submit(read,k)for k in range(4)]
        for j in range(take):
            x,f,o,tgt=processing.pop(0).result()
            if j+4<take:processing.append(tp.submit(read,j+4))
            sl=slice(n,n+len(x))
            for W,v in [(view,x),(motion,f),(labels,tgt),(ref,o)]:W[sl].copy_(torch.from_numpy(v))
            assert len(x)>=clip
            groups.append(np.arange(n,n+len(x)-clip+1))
            n+=len(x)
    ids=torch.from_numpy(np.concatenate(groups)).cuda()
    print('data',n,count,len(ids),round(time.monotonic()-t,1))
    return view,motion,labels,ref,ids,keys
def get_clip(ds,total,steps):
    view,flow,tgt,ref,ids,_=ds
    starts=ids[torch.randint(len(ids),(total,),device='cuda')]
    q=starts[None]+torch.arange(steps,device='cuda')[:,None]
    off=ref[q]-ref[torch.cat([q[:1],q[:-1]],0)]
    read=lambda x,d:x[q].permute(0,1,4,2,3).float()/d
    return (read(view,255.),read(flow,64.),off),read(tgt,255.)
def loss_of(net,teacher,sample,labels):
    (y,occ,mixture,magnitude),_=net(*sample)
    N,B=y.shape[:2]
    gt=labels[:,:,:3].flatten(0,1)
    mask=labels[:,:,3:].flatten(0,1)
    w=F.max_pool2d(mask[:,1:],11,1,5)
    x=y.flatten(0,1)
    gray=x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:3]*.299
    rgb=gray+F.interpolate(F.avg_pool2d(x-gray,2),scale_factor=2,mode='nearest')
    pix=rgb-gt
    # Match motion rather than smoothing the target. Spatial coordinates already follow the estimated centre.
    time=pix.unflatten(0,(N,B))
    vel=(time[1:]-time[:-1]).flatten(0,1)
    flow=mean(vel.abs(),w[B:]+.06)
    freq=mean(peak(pix).abs(),.06+w)
    color=mean(pix.square(),w+.07)
    structure=mean((pix[:,:,1:]-pix[:,:,:-1]).abs(),w[:,:,1:]+.04)+mean((pix[:,:,:,1:]-pix[:,:,:,:-1]).abs(),w[:,:,:,1:]+.04)
    hidden=F.binary_cross_entropy_with_logits(occ.flatten(0,1),mask,reduction='none')
    part=mean(hidden,w+.03)
    v=sample[0].flatten(0,1)
    # Finger illumination is permitted to change across frames, but their boundaries must track the robot.
    hand=(v[:,16:17]+v[:,17:18]).clamp_max(1)
    sharp=mean((rgb-gt).abs(),.006+(w+.09)*hand)
    corr=mean((x-gt).abs(),.12+w)
    local,dynamic,whole,change=semantic(teacher,rgb,gt,mask[:,1:])
    strength=lambda q:(F.avg_pool2d(peak(q).square(),7,2,3)+.00002).sqrt()
    texture=mean((strength(rgb)-strength(gt)).abs(),F.avg_pool2d(w+.03,7,2,3))
    loss=56*color+2.8*freq+4.*structure+3.*flow+.15*part+3.*sharp+2.*corr
    loss+=1.8*local+.54*dynamic+3.8*whole+1.4*change+6.*texture
    return loss,[flow,freq,color,part,sharp,local,whole,change]
def train(tag,steps,batch,clip,probe,registered):
    torch.manual_seed(41065);torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True;torch.set_float32_matmul_precision('high')
    model=VideoMemory(registered).cuda().to(memory_format=torch.channels_last)
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    a,b=list(avg.parameters()),list(model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.002,fused=True)
    teacher=make_teacher();xs=load_dataset(probe,clip)
    start=time.monotonic()
    for step in range(1,steps+1):
        cur=.00022*min(1.,(step+4)/160.)*(.08+.92*.5*(math.cos(step/steps*math.pi)+1.))
        opt.param_groups[0]['lr']=cur
        u,v=get_clip(xs,batch,clip)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):result,parts=loss_of(model,teacher,u,v)
        result.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(a,b,max(.018,2./(step+2)))
        if step in (1,20,steps) or step%200==0:
            print(step,round(result.item(),4),[round(z.item(),5)for z in parts],round((time.monotonic()-start)/step,4),'s/it',torch.cuda.max_memory_reserved()//1048576,flush=True)
        if step==steps or (step==steps//2 and not probe):
            st=dict(params=avg.state_dict(),enabled=registered,keys=xs[-1],clip=clip,steps=step)
            with (root/(tag+'_'+str(step)+'.pt')).open('xb')as f:torch.save(st,f)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv,'--direct'not in sys.argv)

