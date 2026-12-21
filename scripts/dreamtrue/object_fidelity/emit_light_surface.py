from light_surface import ProjectedTexture,load_points,surface_projection
"""Run a single-reference texture transfer model on a causal forecast."""
from emit_registered_renderer import camera,posterior
from sample_actor_view import *
from robust_face_motion import FaceMatcher
from surface_patches import root
from emit_registered_volume import register,fit_one
def load_stack(probe):return base_model(),suite(),camera()
def load_object(tag,probe):
    st=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(st['keys'])<=set(map(key,rows('fit')))
    if not probe:assert len(st['keys'])==432
    net=ProjectedTexture(st['kind']).eval().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(st['model'])
    return load_points(st['cloud'],probe),net
@torch.no_grad()
def align_observation(models,r,data):
    packet=deploy(*models[:2],r,data)
    y,patch,uv,origin,pose,ref,top=packet
    align,stage,rounds=models[-1]
    torch.set_float32_matmul_precision("highest")
    ids,basis,shift,error=fit_one(stage,ref.clone(),top.float().clone(),pose[0,3:6].clone())
    torch.set_float32_matmul_precision("high")
    predicted=[]
    for i in torch.arange(len(pose),device=pose.device).split(12):
        with torch.autocast('cuda',torch.bfloat16):
            obs=patch[i].permute(0,3,1,2).float()/255.
            code=(ids.expand(len(i),-1),basis.expand(len(i),-1,-1),shift.expand(len(i),-1))
            steps=register(align,stage,obs,pose[i],origin[i].float(),code,rounds)
        predicted.append(steps[-1][0].float())
    return y,patch,uv,origin,torch.cat(predicted),ref,top
@torch.inference_mode()
def apply_net(net,packet):
    y,patch,uv,origin,pose,ref,top=packet
    cloud,net=net
    images=y.permute(0,2,3,1).clone()
    for i in torch.arange(len(pose),device=y.device).split(12):
        with torch.autocast('cuda',torch.bfloat16):
            obs=patch[i].permute(0,3,1,2).float()/255.
            input=(obs,uv[i].float()/32.,origin[i].float(),pose[i],ref.expand(len(i),-1,-1,-1),top.expand(len(i),-1).float())
            out=net(surface_projection(cloud,input),*input)[0]
        a,b,c=addr(origin[i])
        images[i[:,None,None],b,c]=out.permute(0,2,3,1)
    assert torch.isfinite(images).all()
    return images.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy(),pose.cpu().numpy()
def render_outputs(models,nets,r,data):
    packet=align_observation(models,r,data)
    for tag,net in nets.items():yield tag,apply_net(net,packet)
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=load_stack(probe)
    nets={tag+'_light'+('_trial'if probe else ''):load_object(tag,probe)for tag in tags}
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
        for tag,(frame,pose) in render_outputs(models,nets,r,data):
            video_write(root/tag/(key(r)+'.mp4'),frame)
            np.save(root/tag/(key(r)+'.npy'),pose,allow_pickle=False)
        print('sealed',key(r),round(time.monotonic()-start,1))
    del models
    for tag in list(nets):
        score(tag,probe)
        print('variant',tag)
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

