"""Compare predicted moving surfaces on identical exported trajectories.
Shared frozen color reconstruction, first RGB, generated video, commanded hands only.
"""
from render_aligned_radiance import *
from neural_point_paint import load as shader
from seal_command_input import frozen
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
    suffix='_paint'+step+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:(pointModel(tag)if tag=='pointFine_14600'else shader(tag))for tag in tags}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        if step.startswith("C"):
            assert step=="C4000"
            pack,estimate=read(r,'4000'),deployment(r)
        else:pack,estimate=frozen(r,step)
        for tag,field in nets.items():
            video_write(root/tag/(key(r)+'.mp4'),emit(models[0],pack,models[1],estimate,field))
        if j%4==0:print('finished',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run(sys.argv[1],[t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

