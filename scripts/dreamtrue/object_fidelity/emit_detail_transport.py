"""Restore only the estimated foreground, using the initial image as appearance evidence."""
from sample_actor_view import *
from fuse_texel_volume import VolumeFusion,read_volume
from texel_frequency import DetailTransport
from surface_patches import root
from invert_texel_volume import fit_one,plane
def load_object(tag,probe):
    st=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert not set(st['keys'])&set(map(key,rows('dev')+rows('test')))
    if not probe:assert set(st['keys'])==set(map(key,rows('fit')))
    stage=read_volume(st['volume'],probe)
    model=DetailTransport(st['kind']).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(st['model'])
    return model,stage
def load_stack(probe):return base_model(),suite()
@torch.no_grad()
def apply_net(model,packet):
    model,stage=model
    y,patch,uv,origin,pose,ref,top=packet
    with torch.no_grad():
        torch.set_float32_matmul_precision("highest")
        ids,basis,shift,error=fit_one(stage,ref.clone(),top.float().clone(),pose[0,3:6].clone())
        torch.set_float32_matmul_precision("high")
    images=y.permute(0,2,3,1).clone()
    for i in torch.arange(len(y),device=y.device).split(12):
        with torch.autocast('cuda',torch.bfloat16):
            evidence=stage.render(plane(stage,ids).expand(len(i),-1,-1,-1,-1),ids.expand(len(i),-1),pose[i],origin[i].float(),basis.expand(len(i),-1,-1),shift.expand(len(i),-1))
            z=model(evidence,patch[i].permute(0,3,1,2).float()/255.,uv[i].float()/32.,origin[i].float(),pose[i],ref.expand(len(i),-1,-1,-1),top.expand(len(i),-1).float())[0]
        a,b,c=addr(origin[i])
        images[i[:,None,None],b,c]=z.permute(0,2,3,1)
    assert torch.isfinite(images).all()
    return images.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
def render_outputs(models,nets,r,data):
    z=deploy(*models,r,data)
    for tag,net in nets.items():yield tag,apply_net(net,z)
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=load_stack(probe)
    nets={tag+'_frequency'+('_trial'if probe else ''):load_object(tag,probe)for tag in tags}
    for tag in nets:(root/tag).mkdir(exist_ok=False)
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
    for tag in list(nets):
        score(tag,probe)
        print('variant',tag)
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

