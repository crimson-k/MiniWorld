"""Causal subpixel transport of visible patches from this clip only. No dynamics model or external templates."""
from read_motion import *
from carry_surface import edge_reader
from memory_crops import read_net,indices
from copy_detail import known,combine
from recall import blur,grey,grid,sample,morph,shrink,warp_pairs,select_bank
from visible_atlas import axis,register,assess,fill,reliability
from torch.nn import functional as F

def register_fine(src,base,vis,full):
    # Solve robust local alignment on an 8x8 neighbourhood, with isotropic smoothness regularization.
    # The old 2-D view is resampled at the end, so resampling never integrates forecast errors between clips.
    def bands(x,shape):
        c=blur(x,3)
        return torch.cat([grey(c),.3*c,.23*shape],1)
    w=bands(src[:,:3],src[:,4:5])
    goal=bands(base,full)
    def deriv(rec):
        a=F.pad(rec,(1,1,1,1),mode='replicate')
        return (a[:,:,1:-1,2:]-a[:,:,1:-1,:-2])*.5,(a[:,:,2:,1:-1]-a[:,:,:-2,1:-1])*.5
    dx,dy=deriv(w)
    signal=torch.cat([w,dx,dy,src[:,3:4]],1)
    g=grid(128,base.device)
    flow=torch.zeros_like(g).expand(len(base),-1,-1,-1)
    for i in range(4):
        y,hx,hy,seen=sample(signal,g+flow).split([5,5,5,1],1)
        valid=seen*vis
        gap=goal-y
        a=valid/(1+(gap/.105).square())
        h=torch.stack([(a*u).sum(1)for u in (hx*hx,hx*hy,hy*hy,hx*gap,hy*gap)],1)
        h=F.avg_pool2d(h,4)
        h=blur(h,5 if i<2 else 3)
        aa,ab,bb,av,bv=h.unbind(1)
        aa=aa+.00052;bb=bb+.00052
        den=(aa*bb-ab.square()).clamp_min(1e-9)
        inc=torch.stack(((bb*av-ab*bv)/den,(aa*bv-ab*av)/den),1)
        inc=F.interpolate(inc.clamp(-1.05,1.05),scale_factor=4,mode='bilinear',align_corners=False)
        flow=flow*.91+.93*inc.permute(0,2,3,1)/64
    uv=g+flow
    return torch.cat([sample(src[:,:3],uv,'bicubic').clamp(0,1),sample(src[:,3:],uv)],1)

def residual(x,z,bank):
    n=len(x)
    rgb=bank.flatten(0,1)
    b=torch.repeat_interleave(z,4,dim=0)
    v=x[:,3:4];h=x[:,4:5]
    vis=v.repeat_interleave(4,0);full=h.repeat_interleave(4,0)
    aligned=register_fine(rgb,b,vis,full)
    y=aligned[:,:3]
    valid=aligned[:,3:4]*vis
    def weighted(a,ks=7):return blur(a*valid,ks)/blur(valid,ks).clamp_min(.12)
    low=y-b
    bias=weighted(low,9)
    # A candidate must be visible where the foreground can still be observed in the current video.
    # A colour cast is allowed; arm edges and completely fabricated texture are rejected.
    error=weighted((low-.78*bias).abs().mean(1,True))
    mis=blur((full-aligned[:,4:5]).abs(),7)
    shift=bias.abs().mean(1,True)
    geometry=reliability(1-mis,.72,.975)*reliability(blur(valid,5),.12,.68)
    lum_match=reliability(.22-shift,.03,.159)*reliability(.18-error,.012,.124)
    def contrast(y):
        a=grey(y);return a-blur(a,5)
    ry=contrast(y);rb=contrast(b)
    yn=weighted(ry.square());bn=weighted(rb.square())
    agree=weighted(ry*rb)/(yn*bn+1.e-9).sqrt()
    strong_y=(yn+.00003).sqrt()
    strong_b=(bn+.00003).sqrt()
    repeated=reliability(agree,.08,.69)
    clearer=reliability(strong_y/strong_b,.90,1.46)
    support=valid*geometry*lum_match
    rich=reliability(strong_y,.010,.040)
    q=support*rich*(.32+.68*repeated)*(.21+.79*clearer)
    rank=q.unflatten(0,(n,4))
    rank[:,0]*=1.8
    selection=blur(rank.flatten(0,1),7).unflatten(0,(n,4)).argmax(1,True)
    def one(t):
        a=t.unflatten(0,(n,4))
        return a.gather(1,selection.expand(-1,1,*a.shape[2:])).squeeze(1)
    crop=one(y-.85*bias)
    confidence=one(q)
    vivid=one(repeated)
    edge=(morph(v,5)-shrink(v,5)).clamp(0.,1.)
    # Suppress enhancements at the predicted gripper-occlusion boundary.
    exposed=(v*reliability(blur(v,3),.18,.81)*(1.-.64*edge))
    safe=exposed*(1.-.80*x[:,5:6])
    detail=(crop-z).clamp(-.28,.28)
    detail=detail-.74*blur(detail,7)
    correction=detail*safe
    # Use an old view to justify contrast only where it independently repeats the current edge.
    consistent=blur((support*repeated).unflatten(0,(n,4)).amax(1),5)
    bright=(z-blur(z,3))+.23*(z-blur(z,7))
    hard=bright*consistent*exposed
    soft=bright*exposed
    return confidence,correction,hard,soft

def choose(z,args,mode):
    q,delta,a,b=args
    if mode=='rawsharp':shift=.78*b
    elif mode=='conserve':shift=.76*a+(.98*q).clamp(0,1)*delta
    elif mode=='transfer':shift=.58*a+(2.7*q).clamp(0,.94)*delta
    elif mode=='transport':shift=.37*a+(4.5*q).clamp(0,1)*delta
    else:raise KeyError(mode)
    # Limit haloing around existing edges.
    floor=(shrink(z,3)-.012).clamp_min(0)
    ceil=(morph(z,3)+.012).clamp_max(1)
    return (z+shift.clamp(-.19,.19)).minimum(ceil).maximum(floor)

@torch.inference_mode()
def main():
    part,step,mode,choices,name,label,rank,world=sys.argv[1:9]
    assert part in ('dev','test') and step in ('4000','3000')
    torch.set_num_threads(1)
    model,metadata=load_model(name)
    tags=choices.split(',')
    assert part=="dev"
    from memory_crops import read_net
    detector=read_net();edge=edge_reader()
    metadata.update({n:sha(p/n)for n in ('silhouette.pt','reproject_edge.pt')})
    metadata.update({n:sha(P(n)) for n in ('read_registered.py','visible_atlas.py')})
    def run(model,cur,initial,arm,tags,offsets):
        old=read(model,cur,initial,arm,['all'],offsets)['all']
        out={tag:old.clone().permute(0,2,3,1)for tag in tags}
        crop,rect=known(initial,cur,arm,detector)
        bank=select_bank(crop,1)
        features=axis(crop)
        assert (bank<=torch.arange(len(bank),device=bank.device)[:,None]).all()
        for ix in torch.arange(1,len(cur),device=cur.device).split(16):
            n=len(ix)
            q=torch.cat((ix,ix[-1:].expand(16-n)))
            boxes=rect[q+1]
            x=crop[q+1]
            rel=crop[bank[q]]
            raw=x[:,None].expand_as(rel).flatten(0,1)
            refs=warp_pairs(raw,rel.flatten(0,1)).unflatten(0,(len(q),4))
            with torch.autocast('cuda',torch.bfloat16):body=edge(x,refs,'all')[0]
            shape=register(features,(q+1)[:,None].expand_as(bank[q]),bank[q],rel,x)
            params=assess(x,shape,True)
            _,r,c=indices(boxes)
            dest=ix[:,None,None],r[:n],c[:n]
            mr=old.permute(0,2,3,1)[q[:,None,None],r,c].permute(0,3,1,2)
            base=fill(x,combine(x,mr,body,'contour'),params,'atlas_focusink')
            a=residual(x,base,refs)
            for k,u in out.items():
                u[dest]=choose(base,a,k)[:n].permute(0,2,3,1)
        return {tag:u.permute(0,3,1,2)for tag,u in out.items()}
    cases=sorted(rows(part),key=length,reverse=True)
    assert len(cases)==(48 if part=='dev'else 120)
    cases=cases[int(rank)::int(world)]
    source=native(part,step)
    dest=p/(part+'_'+label+step)
    dest.mkdir(exist_ok=True)
    record=dict(part=part,stage=step,name=name,metadata=metadata,tags=tags,source=str(source))
    file=dest/('config_'+rank+'.json')
    if file.exists():assert json.loads(file.read_text())==record
    else:file.write_text(json.dumps(record,indent=2))
    print(record)
    if mode=='probe':cases=cases[:1]
    t=time.monotonic()
    with ThreadPoolExecutor(3)as tp:
        pending=[]
        for i,r in enumerate(cases):
            if all(pred(dest/k,r).is_file()for k in tags):continue
            n=length(r)
            with np.load(source/(key(r)+'.npz'),allow_pickle=False)as raw:
                cur=tensor(raw['bgr'])
            assert len(cur)==n
            initial=tensor(read_video(D/r['video'],[0]))
            arm=tensor(robot(r,range(n)))
            args=model,cur,initial,arm,tags,metadata['offsets']
            y=run(*args)
            if mode=='probe':
                for count in (5,46,81):
                    partial=run(model,cur[:count],initial,arm[:count],tags,metadata['offsets'])
                    for k in tags:
                        err=(y[k][:count]-partial[k]).abs().max().item()
                        print('prefix',count,k,err)
                        assert err==0 and torch.equal(y[k][0],cur[0])
            for q in pending:q.result()
            pending=[]
            for k,img in y.items():
                assert torch.isfinite(img).all()
                a=img.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
                pending.append(tp.submit(write,pred(dest/k,r),a,0))
            if i%8==0:print(i+1,len(cases),n,round(time.monotonic()-t,2))
        for q in pending:q.result()
    print('seconds',round(time.monotonic()-t,1),'peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
