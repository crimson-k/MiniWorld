"""Render a temporal decoder on sealed, full-length MiniWorld forecasts.
The only reference is RGB at frame 0. No benchmark geometry is imported here.
"""
from sample_actor_view import *
from clip_material_buffer import get,root
from retrieve_photographs import load_encoder,make_bank,global_bank,Restorer,guide
from common import video_write
import time,sys,json
def restore(tag,probe=False):
    model=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(model['keys'])<=set(map(key,rows('fit')))
    if not probe: assert len(model["keys"])==432
    net=Restorer(model['mode']).cuda().eval().to(memory_format=torch.channels_last)
    net.mode=model['mode']
    net.load_state_dict(model['model'])
    return net
@torch.inference_mode()
def capture(models,r,bgr):
    actor,system=models
    info=inputs_for(r,system)
    im,m0,pose,tf,cmd,field=info
    ref,top=anchor(system[0],im,batchval(robot(r,[0])))
    raw=batchval(bgr)
    y,x,uv,q=observe(actor,raw,torch.cat([raw[:1],raw[:-1]]),info,top)
    g=torch.zeros(len(y),device='cuda',dtype=torch.long)
    return y,(x,uv,g,byte(ref),q.float(),pose,top.float(),tf,g[:1],torch.tensor([len(y)],device='cuda'))
@torch.no_grad()
def emit(net,package,modules):
    y,pack=package
    out=y.permute(0,2,3,1).clone()
    ids=addr(pack[4].long())
    response=[]
    keys,lib=modules
    seed=make_bank(keys,pack[3].permute(0,3,1,2).float()/255.)
    for i in torch.arange(len(y),device=y.device).split(16):
        inputs=get(pack,i,(0,))
        with torch.autocast('cuda',torch.bfloat16):
            x,uv,ref,origin,_,_,tf=inputs
            prior=guide(x[:,0],uv,ref,keys,lib,seed.expand(len(x),-1,-1))
            denoised=net(x[:,0],uv,ref,prior)[0]
        delta=denoised-inputs[0][:,0,:3]
        response.append(delta.permute(0,2,3,1))
    out[ids]+=torch.cat(response)
    assert torch.isfinite(out).all()
    return out.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
def run(tags,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=base_model(),suite();modules=load_encoder(),global_bank()
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    suffix='_retrieval'+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:restore(tag) for tag in tags}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
            assert f['task']==r['task'] and f['episode']==r['source_episode_index']
            bgr=f['bgr']
        assert len(bgr)==length(r)
        pack=capture(models,r,bgr)
        for tag,net in nets.items():video_write(root/tag/(key(r)+'.mp4'),emit(net,pack,modules))
        if j%4==0: print('sealed',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run([t for t in sys.argv[1:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

