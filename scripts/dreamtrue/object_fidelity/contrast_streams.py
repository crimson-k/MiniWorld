"""Same-seed dual forecast ablation. Geometry is estimated from B only.
No target images enter any merge or visibility decision. Output videos use the original exporter.
"""
from render_aligned_radiance import *
from seal_command_input import frozen
from torch.nn import functional as F
def avg(x,w=5):return F.avg_pool2d(x,w,1,w//2,count_include_pad=False)
def mix(left,right,method):
    a,b=left.float(),right.float()
    if method=='simple':return (a+b)*.50
    fine=avg((a-b).abs().mean(1,True))
    # Back off to B if local color disagreement implies incompatible motion.
    trust=torch.exp(-fine/.059).clamp(.025,1.)
    if method=='trust':return a+.5*trust*(b-a)
    change=a-avg(a)
    base=b-avg(b)
    strength=avg(change.abs().mean(1,True))-avg(base.abs().mean(1,True))
    wb=(.65-strength*24.).clamp(.15,.88)*trust
    return a+wb*(b-a)+.28*trust*((1.-wb)*change+wb*base)
@torch.no_grad()
def multi(l,r,net,prior,field,variants):
    (y,bs),trace=l
    z,cs=r
    assert torch.equal(bs[4],cs[4])and torch.equal(bs[3],cs[3])
    ids=addr(bs[4].long());app=[];track=[]
    for i in torch.arange(len(y),device=y.device).split(12):
        x,uv,ref,origin,_,_,tf=get(bs,i,(0,))
        v,uv2,*_=get(cs,i,(0,))
        mem=surface(field,trace,i,bs[2][i],origin[:,0],ref,bs[6][bs[2][i]],False)
        with torch.autocast('cuda',torch.bfloat16):
            rgb=prior(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
            base=net(x[:,0],rgb,mem,uv,ref)[0]
            aux=prior(v[:,0],uv2,ref,origin[:,0],tf[:,0])[0]
            h=net(v[:,0],aux,mem,uv2,ref)[0]
            early=net((x[:,0]+v[:,0])*.5,(rgb+aux)*.5,mem,(uv+uv2)*.5,ref)[0]
        app.append((base-x[:,0,:3],h-v[:,0,:3],early-(x[:,0,:3]+v[:,0,:3])*.5))
    g,b,c=[torch.cat(t).permute(0,2,3,1)for t in zip(*app)]
    def tint(raw,local):
        pic=raw.permute(0,2,3,1).clone()
        pic[ids]+=local
        return pic.permute(0,3,1,2)
    primary=tint(y,g);peer=tint(z,b)
    def merge(code):
        if code=='early':return tint(.5*(y+z),c)
        if code=='baseB':return primary
        return mix(primary,peer,code)
    return {tag:merge(code).permute(0,2,3,1).clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()for tag,code in variants.items()}
def run(step,tags,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=restore('exposureLearndisturbed_5200'),canvas('litArmatlas_4200')
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        keys={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in keys]
        assert len(dev)==8
    suffix='_twin'+step+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:tag for tag in tags};field=pointModel('pointFine_14600')
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        l=frozen(r,step);c=read(r,step)
        results=multi(l,c,models[0],models[1],field,nets)
        for name,array in results.items():video_write(root/name/(key(r)+'.mp4'),array)
        if j%4==0:print('finished',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run(sys.argv[1],[t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

