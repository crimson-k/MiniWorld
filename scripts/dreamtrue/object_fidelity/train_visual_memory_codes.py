"""Learn an image memory without an RGB skip. Training labels only enter the losses."""
from train_visual_lookup import load,jitter,grid,look,pool,home,sha,randomize,torch,np,sys,math,json,time,F,deepcopy,P
from visual_memory_codes import MemoryBottleneck,detail

def sample(ds,i,augment=True):
    n=len(i);v,labels,begin,_=ds
    rng=lambda *p:torch.rand(n,*p,device=i.device)
    j=begin[i]
    a=torch.maximum(j,i-torch.randint(1,4,(n,),device=i.device))
    past=torch.maximum(j,i-torch.randint(4,16,(n,),device=i.device))
    history=torch.stack((i,j,a,past),1)
    rgb=v[history.flatten()].float()/255.
    transform,inv=jitter(n*4,i.device,augment)
    # Keep query targets on the original pixel grid. Bilinear target labels
    # artificially soften the very edges this intervention is meant to recover.
    transform[::4]=torch.eye(4,device=i.device)
    if augment:transform[::4,:2,2]=torch.randint(-5,6,(n,2),device=i.device).float()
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

    return now,references,(target,desired,group[:,1:,6:7])
def objective(result,labels,report=False):
    y,vis,slots=labels
    out,band,alpha,cover,score,gate=result
    observed=vis[:,:1];whole=vis[:,1:]
    focus=F.max_pool2d(observed,7,1,3)
    w=.011+.63*focus+.86*observed
    def avg(q):return (w*q.abs().mean(1,True)).sum()/w.sum().clamp_min(1.)
    target=detail(y)
    h=detail(out)
    rgb=avg(out-y)
    texture=avg(h-target)
    ref=pool(target.abs(),7)
    amount=pool(h.abs(),7)
    contrast=avg(amount-ref)
    direction=avg((h.abs()-target.abs()))
    yy=avg(band-(y-pool(y,5)))
    goal=15.*rgb+7.*texture+9.*contrast+6.*direction+8.*yy
    def seg(pred,true):
        b=pred.sigmoid()
        dice=1.-(2*(b*true).sum()+2)/((b+true).sum()+2)
        ce=F.binary_cross_entropy_with_logits(pred,true)
        return dice+ce
    silhouette=seg(alpha,observed)+.67*seg(cover,whole)
    active=(out.detach()-y).abs().mean(1,True)<.065
    wise=avg(F.binary_cross_entropy_with_logits(score,active.float(),reduction='none'))
    original=F.avg_pool2d(slots.flatten(0,1),4).view_as(gate)
    focus_write=1.-(2*(gate*original).sum()+1)/((gate+original).sum()+1)
    obj=goal+.95*silhouette+.19*wise+.38*focus_write
    if report:
        return torch.stack([obj,rgb*255.,texture*255.,contrast*255.,direction*255.,silhouette,
                            avg(h)*255,avg(target)*255,focus_write])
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
    net=MemoryBottleneck().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    tensors=lambda m:list(m.parameters())+[t for n,t in m.named_buffers()if t.dtype==torch.float32 and n.endswith(('running_mean','running_var'))]
    a,b=map(tensors,(net,ema))
    optimizer=torch.optim.AdamW(net.parameters(),.00018,weight_decay=.0015,fused=True)
    log=dict(train=fit[3],dev=dev[3],code=sha(P(__file__)),net=sha(P('visual_memory_codes.py')),history=[])
    path=home/('memory_codes'+('_probe' if probe else ''))
    total=6650;best=1.e10;t=time.monotonic()
    for count in range(1,(14 if probe else total)+1):
        i=torch.randint(len(fit[2]),(12,),device='cuda')
        i=torch.maximum(i,fit[2][i]+1)
        now,refs,labels=sample(fit,i)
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
