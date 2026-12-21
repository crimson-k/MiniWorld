"""Deferred material models: generate the complete episode first. No annotation input."""
from deferred_light import SurfaceMaterial
from predict_render_pose import observed,solve_pose,load
from sample_actor_view import *
from pose_correspondences import VisualPrior,preview
from render_training_volumes import pack,unpack
from surface_patches import root
def load_stack(probe):
    return (base_model(),suite()),VisualPrior("softPhotos"),load("followPhoto_2100")
def load_object(tag,probe):
    st=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(st['keys'])<=set(map(key,rows('fit')))
    assert st['pose']=='followPhoto_2100'
    if not probe:assert len(st['keys'])==432
    net=SurfaceMaterial(st['mode']).eval().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(st['model'])
    return net
@torch.inference_mode()
def align_observation(models,r,data):
    control,field,follow=models
    packet=observed(control,r,data,field)
    y,patch,uv,origin,pose,ref,top=packet[0]
    p,s=solve_pose(follow,field,packet)
    info=packet[1]
    rays=[]
    for ids in torch.arange(len(pose),device='cuda').split(24):
        z=preview(field,p[-1][ids],origin[ids].float(),tuple(a[ids]for a in info),128)
        rays.append(pack(z))
    return y,patch,uv,origin,torch.cat([p[-1],s[-1]],1),ref,top,info,torch.cat(rays)
@torch.inference_mode()
def apply_net(net,packet):
    y,patch,uv,origin,pose,ref,top,info,rays=packet
    images=y.permute(0,2,3,1).clone()
    for i in torch.arange(len(pose),device=y.device).split(16):
        obs=patch[i].permute(0,3,1,2).float()/255.
        args=(obs,uv[i].float()/32.,origin[i].float(),pose[i],ref.expand(len(i),-1,-1,-1),top.expand(len(i),-1).float(),unpack(rays[i]))
        with torch.autocast('cuda',torch.bfloat16):
            out=net(*args,*(z[i]for z in info))[0]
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
    nets={tag+'_deferred'+('_trial'if probe else ''):load_object(tag,probe)for tag in tags}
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

