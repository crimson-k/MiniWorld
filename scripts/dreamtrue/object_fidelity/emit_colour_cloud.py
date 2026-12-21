"""Evaluate a learned first-frame point field. Only already predicted frames are used."""
from emit_robust_faces import load_stack,align_observation,root,addr,S,video_write,score,area,rows,key,length
from projected_cloud import *
import time,sys,json,numpy as np
@torch.inference_mode()
def render(model,views):
    y,patch,uv,origin,pose,ref,top=views
    final=[y.permute(0,2,3,1).clone() for _ in range(2)]
    with torch.autocast('cuda',torch.bfloat16):
        template=model.encode(ref,top.float(),pose[:1,3:6])
    for i in torch.arange(len(y),device=y.device).split(10):
        B=len(i)
        x=patch[i].permute(0,3,1,2).float()/255.
        c=tuple(t.expand(B,*t.shape[1:])for t in template)
        with torch.autocast('cuda',torch.bfloat16):raw,valid=model.project(c,origin[i].float(),pose[i])
        surf,covered,at,coeff=align_donor(x,raw,valid)
        a,h,w=addr(origin[i])
        for index,mode in enumerate((False,True)):
            out=composite(x,surf,covered,mode)
            final[index][i[:,None,None],h,w]=hwc(out)
    for im in final:assert torch.isfinite(im).all()
    return tuple(im.clamp(0,1).mul_(255.).round_().byte().cpu().numpy()for im in final)
def render_outputs(models,nets,r,data):
    packet=align_observation(models,r,data)
    for tag,net in nets.items():
        outputs=render(net,packet)
        for i,x in enumerate(outputs):
            yield tag+('_edge'if not i else '_color'),x
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=load_stack(probe)
    nets={tag+'_points'+('_trial'if probe else ''):load_points(tag,probe)for tag in tags}
    paths=[k+v for k in nets for v in ("_edge","_color")]
    for tag in paths:(root/tag).mkdir(exist_ok=False)
    items={(z['task'],z['episode'])for z in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if (r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    start=time.monotonic()
    for r in work[:1 if probe else 8]:
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as src:
            assert src['episode']==r['source_episode_index']and str(src['task'])==r['task']
            data=src['bgr']
        assert len(data)==length(r)
        for tag,frame in render_outputs(models,nets,r,data):
            video_write(root/tag/(key(r)+'.mp4'),frame)
        print('sealed',key(r),round(time.monotonic()-start,1))
    del models
    for tag in paths:
        score(tag,probe)
        print('variant',tag)
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

