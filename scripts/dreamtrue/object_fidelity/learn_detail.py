"""Training-time texture supervision. The forward pass sees only MiniWorld and its own keyed memory."""
from learn_surfaces import *
from fine_memory import FineMemory,Judge
def freq(y):
    z=y.mean(1,keepdim=True)
    return torch.cat([z-avg(z,k)for k in [3,5,9]]+[y-avg(y,5)],1)

def supervised(y,t,h,x,p):
    # Boundary supervision includes the narrow visible inner ring, never the robot behind it.
    out,hi,lo,mask,disp=p
    visible=x[:,3:4]
    region=visible*h
    reliability=torch.exp(-4*avg((t-x[:,:3]).abs().mean(1,keepdim=True),7))
    tight=region*reliability
    denom=tight.sum().clamp_min(1)
    def norm(a,w=tight):return (a.abs().mean(1,keepdim=True)*w).sum()/denom
    f,g=map(freq,(y,t))
    colour=norm(y-t)
    pix=norm(grad(y)-grad(t))
    texture=norm(f-g)
    # Compare nearby multiscale band amplitudes even where subpixel location differs.
    local=.58*norm(avg(f.abs(),7)-avg(g.abs(),7),region)+.42*norm(avg(f.abs(),15)-avg(g.abs(),15),region)
    peakspace=F.avg_pool2d(region,8)
    peak=((F.max_pool2d(f.abs(),8)-F.max_pool2d(g.abs(),8)).abs()*peakspace).mean(1).sum()/peakspace.sum().clamp_min(1)
    deform=(disp-avg(disp,5)).abs().mean()
    seg=F.binary_cross_entropy_with_logits(mask,h)
    return 22*colour+9*pix+6*texture+26*local+4*peak+.21*seg+.12*deform

def adversary(critic,now,y,mask,optim,probe):
    w=F.avg_pool2d(mask,8)
    mean=lambda a:(a*w).sum()/w.sum().clamp_min(1)
    optim.zero_grad(set_to_none=True)
    critic.train().requires_grad_(True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        true,pred=critic(torch.cat([y,now.detach()])).chunk(2)
    d=mean(F.relu(1.-true))+mean(F.relu(1.+pred))
    d.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(),2.)
    optim.step()
    critic.eval().requires_grad_(False)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return -mean(critic(now)),d.detach()

@torch.inference_mode()
def validate(net,dev):
    a=[]
    for ix in torch.arange(0,len(dev),5,device='cuda').split(32):
        x,h,y,m=split(dev,ix)
        with torch.autocast('cuda',torch.bfloat16):out,w,_,_,_=net(x,h)
        active=m*x[:,3:4]
        def error(v):
            pix=(v-y).abs().mean(1,keepdim=True)
            d=(grad(v)-grad(y)).abs().mean(1,keepdim=True)
            power=(avg(grad(v).abs(),7)-avg(grad(y).abs(),7)).abs().mean(1,keepdim=True)
            return [pix,d,power]
        items=error(out)+error(x[:,:3])+[w[:,:1],w[:,1:].sum(1,keepdim=True)]
        a.append(torch.stack([(i*active).sum()for i in items]+[active.sum()]))
    z=torch.stack(a).sum(0)
    return (z[:-1]/z[-1]).tolist()

def main():
    tag,phase=sys.argv[1:3]
    assert tag in ('judge','bands')
    probe=phase=='probe'
    torch.set_num_threads(1)
    torch.manual_seed(422)
    t=time.time()
    train,dev=[get_data(k,probe)for k in ['fit','dev']]
    print('loaded',time.time()-t)
    net=FineMemory().cuda().to(memory_format=torch.channels_last)
    raw=torch.load(home/'surface_grain.pt',map_location='cpu',weights_only=True)
    miss,extra=net.load_state_dict(raw['net'],strict=False)
    assert not extra and all(n.startswith(('move.','read_detail.')) for n in miss)
    ema=deepcopy(net).eval().requires_grad_(False)
    state=lambda m:list(m.parameters())+[v for v in m.buffers()if v.dtype==torch.float32]
    weights,copy=state(net),state(ema)
    critic=Judge().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),.00012,weight_decay=.004,fused=True)
    optd=torch.optim.Adam(critic.parameters(),.00011,betas=(.1,.94),fused=True)
    prefix=home/('fine_'+tag+('_probe'if probe else ''))
    n=4300
    best=1e8
    curve=[]
    for i in range(1,(8 if probe else n)+1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.00014*min(1,i/85)*(.22+.78*(1+math.cos(i*math.pi/n))/2)
        args=split(train,torch.randint(len(train),(24,),device='cuda'))
        x,b,y,h=augment(*args,i%3==0)
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x,b)
        loss=supervised(p[0],y,h,x,p)
        if tag=='judge':
            adv,d=adversary(critic,p[0],y,h*x[:,3:4],optd,probe)
            loss=loss+.083*min(1,i/255 if not probe else 1)*adv
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.25)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(copy,weights,max(.009,2/(i+2)))
        if i in (120,n) or i%500==0 or probe and i==8:
            vals=validate(ema,dev)
            score=vals[0]+vals[1]*.65+vals[2]*4
            assert np.isfinite(vals).all() and torch.isfinite(loss)
            print(i,round(time.time()-t,2),round(loss.item(),5),[round(v*255,4)for v in vals[:6]])
            curve.append(dict(step=i,train=loss.item(),dev=vals))
            if score<best or i==n:
                dst=prefix if score<best else prefix.with_name(prefix.name+'_last')
                best=min(score,best)
                torch.save(dict(net=ema.state_dict(),step=i,dev=vals,tag=tag),dst.with_suffix('.writing'))
                dst.with_suffix('.writing').replace(dst.with_suffix('.pt'))
            prefix.with_suffix('.json').write_text(json.dumps(curve,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
