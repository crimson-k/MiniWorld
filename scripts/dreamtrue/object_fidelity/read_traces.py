"""Causal subpixel transport of visible patches from this clip only. No dynamics model or external templates."""
from read_motion import *
from carry_surface import edge_reader
from memory_crops import read_net,indices
from copy_detail import known,combine
from recall import blur,grey,grid,sample,morph,shrink,warp_pairs,select_bank
from visible_atlas import axis,register,assess,fill,reliability
from torch.nn import functional as F

def refine_coords(src,base,vis,full):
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
    return uv


def assemble(crop,features,q):
    # A direct link to the observed anchor and a separate link to the preceding generation.
    n=len(q)
    x=crop[q+1]
    rows=torch.stack([q*0,q],1)
    targets=(q+1)[:,None].expand_as(rows)
    source=crop[rows]
    g=grid(128,q.device).permute(0,3,1,2).mul(.5).add(.5)
    coord=torch.cat([g.expand(n*2,-1,-1,-1),source.flatten(0,1)[:,2:5]],1)
    uv=register(features,targets,rows,coord.view(n,2,5,128,128),x).flatten(0,1)
    coords=2*uv[:,:2]-1.
    warped=sample(source.flatten(0,1)[:,:5],coords.permute(0,2,3,1),'bicubic').clamp(0,1)
    current=x.repeat_interleave(2,dim=0)
    # Regularized deformable correspondence, no support from the target images.
    raw=refine_coords(warped,current[:,:3],current[:,3:4],current[:,4:5])
    lookup=sample(coords,raw)
    im=sample(source.flatten(0,1)[:,:5],lookup.permute(0,2,3,1))
    gap=blur((im[:,:3]-current[:,:3]).abs().mean(1,True),5)
    mismatch=blur((im[:,4:5]-current[:,4:5]).abs(),5)
    shape=reliability(.33-mismatch,.01,.275)
    both=current[:,3:4]*im[:,3:4]
    conf=reliability(both,.15,.82)*shape*torch.exp(-4.5*gap)
    return torch.cat((lookup,conf),1).unflatten(0,(n,2))

def carry(cache,links):
    # Carry anchor *coordinates*, not an image warped many times. Select one correspondence;
    # repeated image interpolation would blur the very letters we want to preserve.
    result=[]
    for k in range(len(links)):
        direct=links[k:k+1,0]
        previous=links[k:k+1,1]
        past=sample(cache,previous[:,:2].permute(0,2,3,1))
        weight=torch.minimum(previous[:,2:3],past[:,2:3]*.982)
        prefer=weight>direct[:,2:3]*.96
        tracking=torch.cat((past[:,:2],weight),1)
        cache=torch.where(prefer,tracking,direct)
        result.append(cache)
    return cache,torch.cat(result)

def lookup(first,x,z,track):
    uv=track[:,:2]
    grid0=uv.permute(0,2,3,1)
    s=sample(first[:,:3].expand(len(z),-1,-1,-1),grid0,'bicubic').clamp(0,1)
    original=sample(first[:,3:4].expand(len(z),-1,-1,-1),grid0)
    # Avoid seams or duplicated lettering when adjacent pixels jump to incompatible surfaces.
    grad=F.pad(uv*64,(1,1,1,1),mode='replicate')
    xx,xy=((grad[:,:,1:-1,2:]-grad[:,:,1:-1,:-2])*.5).split(1,1)
    yx,yy=((grad[:,:,2:,1:-1]-grad[:,:,:-2,1:-1])*.5).split(1,1)
    det=xx*yy-xy*yx
    mass=xx.square()+yx.square()+xy.square()+yy.square()
    geometry=reliability(det,.22,.63)*reliability(2.26-det,.08,.82)*reliability(5.-mass,.38,1.7)
    common=original*x[:,3:4]
    joint=common*reliability(blur(common,3),.48,.94)
    valid=joint*blur(geometry,3)*reliability(track[:,2:3],.17,.78)
    def avg(a,k):return blur(a*joint,k)/blur(joint,k).clamp_min(.13)
    delta=s-z
    low=avg(delta,7)
    error=avg((delta-.78*low).abs().mean(1,True),7)
    identity=reliability(.164-error,.012,.108)*reliability(.165-low.abs().mean(1,True),.006,.125)
    def high(a):
        g=grey(a)
        return g-blur(g,5)
    a,b=high(s),high(z)
    aa=avg(a.square(),9);bb=avg(b.square(),9)
    angle=avg(a*b,9)/((aa*bb).clamp_min(1e-10)).sqrt()
    matching=reliability(angle,.10,.70)
    ratio=((aa+.00008)/(bb+.00008)).sqrt()
    missing=reliability(ratio,1.08,1.60)*reliability(aa.sqrt(),.016,.040)
    keep=reliability(.11-error,.01,.074)*reliability(aa.sqrt(),.012,.052)
    select=valid*identity
    transfer=select*(.15+.85*matching)*(.43*keep+.77*missing)
    clean=(delta-.83*low).clamp(-.36,.36)
    return select,transfer,clean,matching,keep,missing

def use(z,link,tag):
    select,amount,change,agreement,keep,missing=link
    if tag in ('directuv','carryuv'):w=amount*1.55
    elif tag=='fulluv':w=select*(.44+.56*agreement)*(.92+missing)
    elif tag=='fadeuv':w=select*missing*(.64+.45*agreement)
    else:raise KeyError(tag)
    return (z+w.clamp(0,1)*change).clamp(0,1)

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
    metadata.update({n:sha(P(n)) for n in ('read_traces.py','visible_atlas.py')})
    def run(model,cur,initial,arm,tags,offsets):
        old=read(model,cur,initial,arm,['all'],offsets)['all']
        out={tag:old.clone().permute(0,2,3,1)for tag in tags}
        crop,rect=known(initial,cur,arm,detector)
        bank=select_bank(crop,1)
        xy0=grid(128,cur.device).permute(0,3,1,2)
        cache=torch.cat((xy0,crop[:1,3:4]),1)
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
            links=assemble(crop,features,q)
            cache,trace=carry(cache,links)
            dynamic=lookup(crop[:1],x,base,trace)
            immediate=lookup(crop[:1],x,base,links[:,0])
            for k,u in out.items():
                u[dest]=use(base,immediate if k=='directuv' else dynamic,k)[:n].permute(0,2,3,1)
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
