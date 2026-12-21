"""Image-only memory registration trained with tolerance to local contour displacement."""
from learn_fusion import *
from copy_detail import combine

class Detail(SurfaceFusion):
    def forward(self,z,amplitude=1.):
        x,mr,body,banks=z.split((6,3,3,20),1)
        prior=combine(x,mr,body,'contour')
        y,mask,fast,slow=super().forward(torch.cat((x,prior,mr,banks),1),amplitude)
        delta=y-prior
        # The learned correction should retain the luminance and apparent location of the emitted view.
        mod=.22*torch.tanh((delta-.44*blur(delta,7))/.22)
        out=(prior+mod).clamp(0,1)
        return out,mask,fast,slow

def descriptors(pic):
    g=grey(pic)
    y=F.pad(g,(1,1,1,1),mode='replicate')
    dx=y[:,:,1:-1,2:]-y[:,:,1:-1,:-2]
    dy=y[:,:,2:,1:-1]-y[:,:,:-2,1:-1]
    phi=.44*(g-blur(g,7))
    return torch.cat((dx,dy,phi,.37*g,.18*pic),1)

def residual_min(a,b):
    # Training-only symmetric nearest match with an explicit one-pixel tolerance.
    rise=lambda q:F.pad(q,(1,1,1,1),mode='replicate')
    neighbors=F.unfold(rise(b),kernel_size=3).view(len(b),b.shape[1],9,128,128)
    d=(neighbors-a[:,:,None]).abs().mean(1)
    d=d+torch.tensor([.005,.003,.005,.003,0.,.003,.005,.003,.005],device=d.device)[None,:,None,None]
    return d.amin(1,True)
def compare(z,res,y,m,profile):
    x,mr,base=z[:,:6],z[:,6:9],z[:,9:12]
    prior=combine(x,mr,base,'contour')
    out,mask,fast,slow=res
    seen=x[:,3:4]
    a,b,_=align_target(x,y,m)
    pred=yuv(out)
    own=morph(seen,5)
    common=b*seen
    field=(morph(b,5)*own)
    band=(morph(b,7)+morph(-b,7))*own
    w=field+.73*band
    actual=descriptors(pred)
    ref=descriptors(a)
    shape=mavg(residual_min(actual,ref)+residual_min(ref,actual),w)
    # Texture is supervised by amplitude and direction, even where physical position is wrong.
    ca,cb=bright(grey(pred)),bright(grey(a))
    def mag(v):return torch.cat((blur(v.abs(),5),blur(v.abs(),9),.32*morph(v.abs(),5)),1)
    energy_a,energy_b=mag(ca),mag(cb)
    texture=mavg((energy_a-energy_b).abs(),common)
    gap=mavg((1.07*energy_b-energy_a).relu(),common)
    ph=mavg((actual[:,:2]-ref[:,:2]).abs(),common)
    photo=mavg((pred-a).abs(),common)
    low=mavg((blur(pred-y,5)).abs(),m*seen)
    keep=mavg((out-prior).abs(),(1.-field)*own)
    # A scalar image loss does not condition the reader on ground-truth pose.
    def global_mse(q):
        wt=morph(m,9)*own
        return ((q-y).square().mean(1,True)*wt).sum((1,2,3))+.002*wt.sum((1,2,3))+1.e-4
    fit=(global_mse(pred)/global_mse(yuv(prior))).log().mean()
    if profile=='phase':
        return 20*shape+11*texture+9*gap+13*photo+4*low+3*ph+.45*fit+12*keep
    if profile=='relief':
        return 28*shape+17*texture+38*gap+10*photo+2*low+1.8*ph+.22*fit+12*keep
    raise KeyError(profile)
def train():
    profile,mode=sys.argv[1:3]
    probe=mode=='probe'
    torch.set_num_threads(1);torch.manual_seed(289)
    net=Detail().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).requires_grad_(False).eval()
    copy=lambda mod:list(mod.parameters())+[a for a in mod.buffers() if a.dtype==torch.float32]
    x,y1=map(copy,(net,ema))
    opt=torch.optim.AdamW(net.parameters(),.0002,weight_decay=.0015,fused=True)
    train,dev=[load(k,probe) for k in ('fit','dev')]
    path=p/('fusion_'+profile+('_trial' if probe else ''))
    count=2600
    t=time.monotonic();best=-1e9
    report=dict(source=sha(P('learn_context.py')),inputs=sha(P('carry_surface.py')),curve=[],profile=profile,steps=count)
    for i in range(1,(6 if probe else count)+1):
        z,y,m=value(train,torch.randint(len(train),(16,),device='cuda'))
        # Occasional write failures. Never fill a missing reference with target pixels.
        rnd=torch.rand(len(z),1,1,1,device='cuda')
        z[:,17:]*=rnd>.08
        z[:,12:17]*=rnd<.95
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.000155*min(1.,i/105)*(.12+.88*(1+math.cos(math.pi*i/count))*.5)
        with torch.autocast('cuda',torch.bfloat16):res=net(z)
        obj=compare(z,res,y,m,profile)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.55,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(y1,x,max(.011,2./(i+2)))
        if i in (140,count) or i%500==0 or probe and i==6:
            assert any(v.abs().max()>.00001 for k,v in ema.named_buffers()if k.endswith('running_mean'))
            values=val(ema,dev,probe)
            r=values[0]
            score=float(r[0]-.40*r[1]-.84*r[2]-1.82*r[3]-(4.6 if profile=='phase'else 6.2)*abs(1.02-r[4]))
            report['curve'].append(dict(step=i,seconds=round(time.monotonic()-t,1),score=score,val=values.tolist()))
            print(i,round(time.monotonic()-t,1),round(obj.item(),4),values.round(4),flush=True)
            if score>best:
                best=score;report['chosen']=i
                tmp=path.with_suffix('.writing')
                torch.save(dict(net=ema.state_dict(),profile=profile,step=i),tmp)
                tmp.replace(path.with_suffix('.pt'))
            path.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()//2**20))
if __name__=='__main__':train()
