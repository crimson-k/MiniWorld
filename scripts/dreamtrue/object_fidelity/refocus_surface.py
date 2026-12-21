"""Render a temporal decoder on sealed, full-length MiniWorld forecasts.
The only reference is RGB at frame 0. No benchmark geometry is imported here.
"""
from sample_actor_view import *
from clip_material_buffer import get,root
from render_lit_robot import restore as canvas
from aligned_radiance import AlignedRadiance
from moving_prior_inputs import deployment,surface
from render_moving_radiance import load as pointModel,register
from surface_response import load as tangentModel
from pose_correspondences import center
import numpy as np
from sealed_camera_stream import read

from common import video_write
import time,sys,json
def restore(tag,probe=False):
    model=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(model['keys'])<=set(map(key,rows('fit')))
    if not probe: assert len(model["keys"])==432
    net=AlignedRadiance(model['mode']).cuda().eval().to(memory_format=torch.channels_last)
    net.mode=model['mode']
    net.load_state_dict(model['model'])
    return net
@torch.no_grad()
def emit(net,package,prior,tracker,splat):
    y,pack=package
    out=y.permute(0,2,3,1).clone()
    ids=addr(pack[4].long());response=[]
    for i in torch.arange(len(y),device=y.device).split(12):
        x,uv,ref,origin,poses,_,tf=get(pack,i,(0,))
        mem=surface(splat,tracker,i,pack[2][i],origin[:,0],ref,pack[6][pack[2][i]],False)
        with torch.autocast('cuda',torch.bfloat16):
            base=prior(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
            denoised=net(x[:,0],base,mem,uv,ref)[0]
        delta=denoised-x[:,0,:3]
        response.append(delta.permute(0,2,3,1))
    out[ids]+=torch.cat(response)
    assert torch.isfinite(out).all()
    return out.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
def run(tags,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=pointModel('pointFine_14600'),canvas('litArmatlas_4200'),tangentModel('pointTangent_11200')
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    step='4000'
    suffix='_reproject'+('_dev48'if full else '')+('_probe'if probe else '')
    net=restore("movingReadcontext_2700")
    nets={tag+suffix:net for tag in tags}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        pack=read(r,step)
        track,code,basis,unc=deployment(r)
        use=torch.from_numpy(np.load(root/'contactObserved_4400_touch'/(key(r)+'.npy'))).cuda()
        for tag,net in nets.items():
            method=tag.split("_")[0]
            is_aniso=method.startswith("tangent")
            k=models[2 if is_aniso else 0]
            est,orientation=use,basis
            if method.endswith("Fit"):
                q,orientation,lo,hi=register(k,code,use[:1,3:6],basis,pack[1][3],pack[1][6],40)
                est=center(use,q.expand(len(use),-1))
                if j==0:print(method,float(hi),float(lo))
            elif method.endswith("Plain"):
                est=track
            else:assert method.endswith("Touch")
            v=emit(net,pack,models[1],(est,code,orientation,unc),k)
            video_write(root/tag/(key(r)+'.mp4'),v)
        if j%4==0: print('sealed',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run([t for t in sys.argv[1:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

