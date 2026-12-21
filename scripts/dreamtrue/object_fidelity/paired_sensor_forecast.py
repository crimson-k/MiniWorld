"""Same-seed dual forecast ablation. Geometry is estimated from B only.
No target images enter any merge or visibility decision. Output videos use the original exporter.
"""
from render_aligned_radiance import *
from seal_command_input import frozen
from torch.nn import functional as F
from paired_sensor_fusion import TwinDecoder,sources
from neural_point_paint import load as shader
def restore2(tag):
    m=torch.load(root/(tag+".pt"),weights_only=False,map_location="cpu")
    assert len(set(m["keys"]))==[0,96,240,432][m["block"]] and set(m["keys"])<=set(map(key,rows("fit")))
    layer=TwinDecoder(m["mode"]).eval().cuda().to(memory_format=torch.channels_last)
    layer.load_state_dict(m["model"])
    return layer
@torch.no_grad()
def multi(l,r,net,prior,field,variants):
    (y,bs),trace=l
    z,cs=r
    assert torch.equal(bs[4],cs[4])and torch.equal(bs[3],cs[3])
    ids=addr(bs[4].long());results={k:[]for k in variants}
    for i in torch.arange(len(y),device=y.device).split(10):
        x,uv,ref,origin,_,_,tf=get(bs,i,(0,))
        v,uv2,*_=get(cs,i,(0,))
        mem=surface(field,trace,i,bs[2][i],origin[:,0],ref,bs[6][bs[2][i]],False)
        with torch.autocast("cuda",torch.bfloat16):
            left,right=sources(prior,net,x[:,0],v[:,0],uv,uv2,mem,ref,origin[:,0],tf[:,0])
            for name,decoder in variants.items():
                output=decoder(left,right,mem)[0]
                results[name].append((output-x[:,0,:3]).permute(0,2,3,1))
    def video(x):
        out=y.permute(0,2,3,1).clone()
        out[ids]+=torch.cat(x)
        assert torch.isfinite(out).all()
        return out.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
    return {tag:video(history)for tag,history in results.items()}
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
    suffix='_reliable'+step+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:restore2(tag)for tag in tags};field=shader('viewcolourplane_6400')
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

