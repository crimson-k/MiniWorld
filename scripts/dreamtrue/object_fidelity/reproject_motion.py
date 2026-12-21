"""Train appearance retrieval with small pose error removed from the training loss.
No simulated patch, coordinates or mask is passed to the reconstruction model.
"""
from learn_surfaces import *
from fine_memory import FineMemory
from train_rgb import gray,roughness,grow
from recall import grid

@torch.no_grad()
def align_target(x,y,m):
    # Score +/-6 px offsets from foreground overlap and color. Equivalent to a local
    # cross-correlation. The shift moves only the loss target, never a generated image.
    a=x[:,:3];p=x[:,3:4]
    n=len(x)
    t=torch.arange(-6,7,device=x.device)
    left=torch.cat((p,p*a.square().mean(1,True),p,p*a),1)
    right=torch.cat((m,m,m*y.square().mean(1,True),m*y),1)
    left=F.pad(left,(0,16,0,16))
    right=F.pad(right,(0,16,0,16))
    product=torch.fft.rfft2(left).conj()*torch.fft.rfft2(right)
    error=product[:,1]+product[:,2]-2*product[:,3:].mean(1)
    stat=torch.fft.irfft2(torch.stack((product[:,0],error),1))
    both,gap=stat[:,:,t[:,None],t[None]].unbind(1)
    area=(p+m).sum((2,3))[:,:,None]
    iou=both/(area-both).clamp_min(1)
    cost=1.-iou+2.8*gap/(both.clamp_min(1))+.00105*(t[:,None].square()+t[None].square())
    best=cost.flatten(1).argmin(1)
    dx,dy=t[best%13],t[best//13]
    strong=iou.flatten(1).max(1).values>.24
    delta=torch.stack((dx,dy),1)*strong[:,None]
    idx=grid(128,x.device)+delta[:,None,None].float()/64
    z=F.grid_sample(torch.cat((y,m),1),idx,mode='nearest',padding_mode='border',align_corners=False)
    return z[:,:3],z[:,3:4],delta

def criterion(x,y,m,p,tone):
    out,hi,lo,mask,disp=p
    current=x[:,:3]
    visible=x[:,3:4]
    weight=m*visible
    mismatch=avg((current-y).abs().mean(1,True),11)
    trusted=torch.exp(-3.8*mismatch)
    region=weight*(.42+.58*trusted)
    def mean(a,m):
        return (a.mean(1,True)*m).sum()/m.sum().clamp_min(1.)
    color=mean((out-y).abs(),region)
    edge=mean((grad(out)-grad(y)).abs(),region)
    g,b=map(roughness,(out,y))
    detail=mean((g-b).abs(),region)
    def energy(u):
        return torch.cat([avg(u.abs(),7),avg(u.abs(),13),F.max_pool2d(u.abs(),5,1,2)],1)
    e,f=energy(g),energy(b)
    lack=mean(F.relu(1.08*f-e),region)
    extra=mean(F.relu(e-1.17*f),region)
    # Texture contrast should survive the inevitable 1-2 pixel alignment uncertainty.
    r=gray(out);s=gray(y)
    def mag(q):
        dx=q[:,:,1:-1,2:]-q[:,:,1:-1,:-2]
        dy=q[:,:,2:,1:-1]-q[:,:,:-2,1:-1]
        return F.pad((dx.square()+dy.square()+1e-6).sqrt(),(1,1,1,1),mode='replicate')
    a=mag(r);target=mag(s)
    band=(grow(m,7)+grow(-m,7))*grow(visible,3)*trusted
    signal=mean((grow(a,3)-grow(target,3)).abs(),band)
    pn=(a-.083).mul(52).sigmoid()
    tn=(target-.083).mul(52).sigmoid()
    miss=(tn*(1.-grow(pn,3))*band).sum()/(tn*band).sum().clamp_min(1)
    surplus=(pn*(1.-grow(tn,3))*band).sum()/(pn*band).sum().clamp_min(1)
    # Keep memory from hallucinating a second object in occluded pixels.
    keep=mean((out-current).abs(),1-visible)
    aux=F.binary_cross_entropy_with_logits(mask,m)
    value=20*color+9.5*edge+5*detail+(22 if tone=='texture'else 11)*lack+9*extra
    return value+4*signal+4*keep+1.42*(miss+surplus)+.105*aux+.17*(disp-avg(disp)).abs().mean()
@torch.inference_mode()
def evaluate(net,ds,probe):
    lines=[]
    for i in torch.arange(0,len(ds),8,device='cuda').split(24):
        x,h,y,m=split(ds,i)
        with torch.autocast('cuda',torch.bfloat16):q=net(x,h)[0]
        v=x[:,3:4];a,b,d=align_target(x,y,m)
        raw=x[:,:3]
        def stat(pred,y,region):
            r,g=map(roughness,(pred,y))
            return torch.stack([(arr.mean(1,True)*region).sum()for arr in ((pred-y).abs(),(r-g).abs(),r.abs(),g.abs(),(avg(r.abs(),7)-avg(g.abs(),7)).abs())]+[region.sum()])
        lines.append(torch.stack((stat(q,a,b*v),stat(q,y,m*v),stat(raw,a,b*v),stat(raw,y,m*v))))
        if probe:break
    data=torch.stack(lines).sum(0)
    return (data[:,:-1]/data[:,-1:].clamp_min(1.)*255).cpu().numpy()

def train():
    name,phase=sys.argv[1:3]
    probe=phase=='probe'
    assert name in ('texture','edge')
    torch.manual_seed(160)
    torch.set_num_threads(1)
    xs,dev=[get_data(kind,probe)for kind in ('fit','dev')]
    net=FineMemory().to('cuda',memory_format=torch.channels_last)
    pre=home/'fine_bands.pt'
    net.load_state_dict(torch.load(pre,weights_only=True,map_location='cpu')['net'])
    e=deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.00011,weight_decay=.002,fused=True)
    state=lambda m:list(m.parameters())+[q for q in m.buffers() if q.dtype==torch.float32]
    u,v=state(net),state(e)
    path=home/('reproject_'+name+('_probe' if probe else ''))
    report=dict(version='surface_appearance_v1',initial=sha(pre),training=list(map(key,rows('fit'))),dev=list(map(key,rows('dev'))),log=[])
    best=1.e6
    t=time.monotonic()
    n=3500
    for i in range(1,(6 if probe else n)+1):
        opt.zero_grad(set_to_none=True)
        ix=torch.randint(len(xs),(24,),device='cuda')
        x,h,y,m=split(xs,ix)
        # Check correlation sign using a known synthetic offset at pilot time.
        if probe and i==1:
            u0=torch.zeros_like(x[:1]);u0[:,:,33:86,35:91]=1
            q,r,d=align_target(u0,torch.roll(u0[:,:3],(3,-4),(-2,-1)),torch.roll(u0[:,3:4],(3,-4),(-2,-1)))
            assert d.tolist()==[[-4,3]] and torch.equal(q,u0[:,:3]),d
        a,b,delta=align_target(x,y,m)
        rnd=torch.rand(len(x),1,1,1,1,device=x.device)
        h[:,1:]*=(rnd>.11)
        h[:,:1]*=(rnd<.85)
        opt.param_groups[0]['lr']=.000135*min(1.,i/100)*(.19+.81*(1+math.cos(math.pi*i/n))/2)
        with torch.autocast('cuda',torch.bfloat16):p=net(x,h)
        score=criterion(x,a,b,p,name)
        score.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.4,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(v,u,max(.012,2/(i+2)))
        if i in (120,n) or i%500==0 or probe and i==6:
            d=evaluate(e,dev,probe)
            val=float((d[0,0]+d[0,1]*1.45+3*d[0,4]+.65*(d[1,0]+d[1,1]))+.88*abs(d[0,2]-1.04*d[0,3]))
            print(i,round(time.monotonic()-t,1),round(score.item(),4),d.round(3))
            report['log'].append(dict(steps=i,score=val,metrics=d.tolist()))
            if val<best:
                best=val
                report['chosen_step']=i
                torch.save(dict(net=e.state_dict(),variant=name,step=i),path.with_suffix('.writing'))
                path.with_suffix('.writing').replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':train()
