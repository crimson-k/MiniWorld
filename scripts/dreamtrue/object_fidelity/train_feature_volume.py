"""Train the feature-volume camera readout. The only supervision inputs are
the RGB reconstruction target and training annotations. No mesh or asset I/O.
"""
from train_visual_lookup import load,jitter,grid,look,pool,home,sha,randomize,torch,np,sys,math,json,time,F,deepcopy,P
from visual_volume import VolumeMemory

@torch.no_grad()
def camera_target(p):
    # An approximate 2-D surface center/scale and the relative view rotation.
    z=p[:,:,2,3:4].clamp_min(.22)
    loc=(p[:,:,:2,3]/z-63.5)/64.
    f=p[:,:,:2,:3]
    axis=p[:,:,2:3,:3]
    u=f-(f*axis).sum(3,True)*axis
    scale=u.norm(dim=3).mean(2,True)*.128/64./z
    r=torch.cat((F.normalize(u,dim=3),axis),2)
    return torch.cat((loc,scale),2),r@r[:,1:2].transpose(2,3)

def sample(ds,i,augment=True):
    n=len(i);v,labels,begin,_=ds
    rng=lambda *p:torch.rand(n,*p,device=i.device)
    j=begin[i]
    a=torch.maximum(j,i-torch.randint(1,4,(n,),device=i.device))
    past=torch.maximum(j,i-torch.randint(4,16,(n,),device=i.device))
    history=torch.stack((i,j,a,past),1)
    rgb=v[history.flatten()].float()/255.
    transform,inv=jitter(n*4,i.device,augment)
    source=grid(128).to(i.device).flatten(2)*64.+63.5
    coord=((transform[:,:2,:2]@source+transform[:,:2,2:3]-63.5)/64.).view(n*4,2,128,128)
    group=look(rgb,coord).unflatten(0,(n,4))
    target=group[:,0,:3];desired=group[:,0,6:8]
    now=randomize(target,1.12)
    if augment:
        # Hide details of some materials in the query. They can be reconstructed
        # only by looking up features in the initial and earlier camera views.
        coarse=F.interpolate(F.avg_pool2d(target,7,7),(128,128),mode='bilinear',align_corners=False)
        missing=F.interpolate(rng(1,5,5),(128,128),mode='bilinear',align_corners=False)
        spread=(missing*3.-.9).clamp(0,1)*(rng(1,1,1)<.29)
        now=torch.lerp(now,coarse,spread)
    references=group[:,1:,:3].clone()
    recent=randomize(references[:,1:].flatten(0,1),.83).unflatten(0,(n,2))
    if augment:
        # Occasionally substitute the real, independently generated history.
        choose=(rng(1,1,1,1)<.19)
        recent=torch.where(choose,group[:,2:,3:6],recent)
    references[:,1:]=recent
    camera=inv@labels[history.flatten(),0]
    orientation=camera_target(camera.unflatten(0,(n,4)))
    return now,references,(target,desired,orientation)

def detail(x):
    y=x.mean(1,True)
    return torch.cat([y-pool(y,k) for k in (3,5,9)],1)
def objective(result,labels,report=False):
    y,vis,(location,rotation)=labels
    out,paint,draft,alpha,cover,score,t,r,retrieved=result
    observed=vis[:,:1];whole=vis[:,1:]
    edge=F.max_pool2d(observed,5,1,2)
    w=.025+.63*edge+.72*observed
    def avg(q):return (w*q.abs().mean(1,True)).sum()/w.sum().clamp_min(1.)
    target=detail(y)
    def error(z):
        h=detail(z)
        rgb=avg(z-y)
        texture=avg(h-target)
        near=avg(pool(h.abs(),7)-pool(target.abs(),7))
        bias=avg((target.abs()-h.abs()).relu())
        return torch.stack([rgb,texture,near,bias])
    e=error(out)
    p=error(paint)
    a=error(draft)
    weight=e.new_tensor([17.,8.,10.,6.])
    goal=((e+.62*p+.12*a)*weight).sum()
    def seg(pred,true):
        b=pred.sigmoid()
        dice=1.-(2*(b*true).sum()+2)/((b+true).sum()+2)
        ce=F.binary_cross_entropy_with_logits(pred,true)
        return dice+ce
    silhouette=seg(alpha,observed)+.64*seg(cover,whole)
    d=(t-location.clamp(-2,2)).abs()
    pose_active=(location[:,:,:2].abs().amax(-1)<1.40).float()
    av=lambda v:(v*pose_active).sum()/pose_active.sum().clamp_min(1.)
    loc=av(d.mean(-1))
    ori=av((r-rotation).abs().mean((2,3)))
    target_gate=((draft.detach()-y).abs().mean(1,True)>(paint.detach()-y).abs().mean(1,True)).float()
    wise=avg(F.binary_cross_entropy_with_logits(score,target_gate,reduction='none'))
    obj=goal+1.12*silhouette+2.1*loc+1.75*ori+.16*wise
    if report:
        ret=torch.cat([torch.stack([obj,loc,ori,silhouette]),e[:3]*255.,p[:1]*255.,torch.stack([avg(detail(out))*255,avg(target)*255,retrieved.mean(),score.sigmoid().mean()])])
        return ret
    return obj

@torch.no_grad()
def verify(net,dev,probe):
    ix=torch.arange(0,len(dev[2]),12,device='cuda')
    ix=ix[ix>dev[2][ix]]
    values=[]
    for slots in ix.split(12):
        x,refs,truth=sample(dev,slots,False)
        with torch.autocast('cuda',torch.bfloat16):z=net(x,refs)
        values.append(objective(z,truth,True))
        if probe:break
    return torch.stack(values).mean(0).cpu().numpy()
def train():
    mode=sys.argv[1]
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(771)
    fit,dev=map(load,['fit','dev'])
    assert not(set(fit[3])&set(dev[3]))
    net=VolumeMemory().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    tensors=lambda m:list(m.parameters())+[t for n,t in m.named_buffers()if t.dtype==torch.float32 and n.endswith(('running_mean','running_var'))]
    a,b=map(tensors,(net,ema))
    optimizer=torch.optim.AdamW(net.parameters(),.00018,weight_decay=.0015,fused=True)
    log=dict(train=fit[3],dev=dev[3],code=sha(P(__file__)),net=sha(P('visual_volume.py')),history=[])
    path=home/('feature_vol'+('_probe' if probe else ''))
    total=5900;best=1.e10;t=time.monotonic()
    for count in range(1,(14 if probe else total)+1):
        i=torch.randint(len(fit[2]),(12,),device='cuda')
        i=torch.maximum(i,fit[2][i]+1)
        now,refs,labels=sample(fit,i)
        if count==1:
            loc,r=labels[-1]
            assert (r[:,1]-torch.eye(3,device='cuda')[None]).abs().max()<.0001
            print('scale',loc[...,2].mean().item(),'center',loc[:,:,:2].abs().mean().item())
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr']=.00028*min(1.,count/145)*(.10+.90*(.5+.5*math.cos(math.pi*count/total)))
        with torch.autocast('cuda',torch.bfloat16):p=net(now,refs)
        loss=objective(p,labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.9,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.012,2/(count+2)))
        if count in (140,total)or count%500==0 or probe and count==14:
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(532)
                r=verify(ema,dev,probe)
            print('step',count,round(time.monotonic()-t,2),'loss',round(float(loss.detach()),4),'dev',r.round(4),flush=True)
            log['history'].append(dict(step=count,score=r.tolist()))
            if r[0]<best:
                best=float(r[0]);log['selected']=count
                name=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),step=count),name)
                name.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(log))
    print('peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':train()
