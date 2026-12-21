"""Compare rigid print transfer on all development trajectories across six domains."""
from sample_actor_view import *
from render_calibrated_view import packet,root
from anchored_planar import project,assess,compose_curve
from common import video_write
import time,sys,json
@torch.inference_mode()
def render(models,r,bgr,policy,modes):
    torch.set_float32_matmul_precision("high")
    y,s,uv,origin,coarse,ref,top=deploy(*models,r,bgr)
    p,k,basis,err=packet(r,'combined')
    if policy=='command':p=coarse
    torch.set_float32_matmul_precision("highest")
    v=s.permute(0,3,1,2).float()/255.
    blocks=[]
    for i in torch.arange(len(s),device='cuda').split(12):
        local=ref.expand(len(i),-1,-1,-1)
        w=project(v[i],local,top.float(),origin[i].float(),p[i])
        blocks.append(assess(v[i],local,w))
    views=tuple(map(torch.cat,zip(*blocks)))
    a,b,c=addr(origin)
    for mode in modes:
        result=y.permute(0,2,3,1).clone()
        boost=compose_curve(v,views,mode)
        result[a,b,c]+=boost.permute(0,2,3,1)
        assert torch.isfinite(result).all()
        z=result.clamp_(0.,1.).mul_(255).round_().byte().cpu().numpy()
        score=views[2][:,0].flatten().cpu().numpy()
        error=views[2][:,1].flatten().cpu().numpy()
        print(mode,round(float(boost.abs().mean())*255,3),round(float(score.mean()),4),round(float(error.mean()),4))
        yield mode,z
def run(policy,probe,full):

    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=base_model(),suite()
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    modes=['direct','tight','texture']
    suffix=('_dev48'if full else '')+('_check'if probe else '')
    tags={m:'anchorPlane_'+policy+'_'+m+suffix for m in modes}
    for tag in tags.values():(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
            assert f['task']==r['task'] and f['episode']==r['source_episode_index']
            bgr=f['bgr']
        assert len(bgr)==length(r)
        for mode,movie in render(models,r,bgr,policy,modes):
            video_write(root/tags[mode]/(key(r)+'.mp4'),movie)
        print('sealed',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models
    for tag in tags.values():
        print(tag);score(tag,probe)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv,'--full'in sys.argv)

