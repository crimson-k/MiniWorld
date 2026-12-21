"""Render a temporal decoder on sealed, full-length MiniWorld forecasts.
The only reference is RGB at frame 0. No benchmark geometry is imported here.
"""
from sample_actor_view import *
from clip_material_buffer import get,root
from render_lit_robot import restore as canvas
from colour_bridge import PhotoProcess
from sealed_camera_stream import read
from predict_grip_trajectory import reader as track,feed,input_view
from common import video_write
import time,sys,json
def restore(tag,probe=False):
    model=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(model['keys'])<=set(map(key,rows('fit')))
    if not probe: assert len(model["keys"])==432
    net=PhotoProcess(model['mode']).cuda().eval().to(memory_format=torch.channels_last)
    net.mode=model['mode']
    net.load_state_dict(model['model'])
    return net
@torch.no_grad()
def prepare(pack,tracker):
    x,uv,g,ref,origin,pose,top,tf,start,size=pack
    obs=input_view(x,pose,tf,origin,ref[0])
    torch.set_float32_matmul_precision("highest");torch.backends.cudnn.allow_tf32=False
    motion=feed(tracker,obs)[0]
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    return motion
@torch.no_grad()
def emit(net,package,prior,tracker,schedule):
    y,pack=package
    out=y.permute(0,2,3,1).clone()
    ids=addr(pack[4].long());response=[]
    for i in torch.arange(len(y),device=y.device).split(12):
        x,uv,ref,origin,poses,_,tf=get(pack,i,net.stamps)
        seq=(i[:,None]-i.new_tensor(net.stamps)[None,:]).clamp_min(0)
        motion=tracker[seq]
        with torch.autocast('cuda',torch.bfloat16):
            base=prior(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
            state=net.observe(x,uv,ref,origin,motion,base)
            current=base
            for tick in range(schedule,0,-1):
                level=current.new_full((len(current),1,1,1),tick/schedule)
                clean=net(state,current,level)
                # Conditional posterior mean in a residual bridge. No fresh
                # high-frequency noise is injected into the video late in a step.
                current=torch.lerp(current,clean,1./tick)
            denoised=current
        delta=denoised-x[:,0,:3]
        response.append(delta.permute(0,2,3,1))
    out[ids]+=torch.cat(response)
    assert torch.isfinite(out).all()
    return out.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
def run(tags,probe,full,schedule):
    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=track('slipFitphysical_4300'),canvas('litArmatlas_4200')
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    step='3000' if '--early'in sys.argv else '4000'
    suffix='_bridge'+str(schedule)+('' if step=='4000' else '_3000')+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:restore(tag) for tag in tags}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        pack=read(r,step)
        trajectory=prepare(pack[1],models[0])
        for tag,net in nets.items():video_write(root/tag/(key(r)+'.mp4'),emit(net,pack,models[1],trajectory,schedule))
        if j%4==0: print('sealed',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run([t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv,int(sys.argv[1]))

