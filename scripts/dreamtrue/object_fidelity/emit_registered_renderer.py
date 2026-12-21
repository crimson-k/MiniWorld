"""Re-evaluate camera-conditioned registration as a full renderer input. No target video region is accessed."""
from emit_registered_volume import ShapeRegister,register,fit_one,read_volume,load_stack,root
from sample_actor_view import *
from emit_actor_layers import render_actor
def camera():
    ap=torch.load(root/'alignVolume_3400.pt',map_location='cpu',weights_only=False)
    assert set(ap['keys'])==set(map(key,rows('fit')))
    m=ShapeRegister().cuda().eval().to(memory_format=torch.channels_last)
    m.load_state_dict(ap['weight'])
    return m,read_volume(ap['volume'],False),ap['rounds']
@torch.no_grad()
def posterior(system,r,data,refiner):
    val=inputs_for(r,system[1])
    im,m0,pose,tf,cmd,field=val
    ref,top=anchor(system[1][0],im,batchval(robot(r,[0])))
    raw=batchval(data)
    prev=torch.cat([raw[:1],raw[:-1]])
    _,patch,_,origin=observe(system[0],raw,prev,val,top)
    align,stage,rounds=refiner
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
    update=torch.cat(predicted)
    return im,m0,update,tf,cmd,field
def render_outputs(models,nets,r,data):
    val=posterior(models[:2],r,data,models[-1])
    for tag,net in nets.items():yield tag,(render_actor(net,val,data),val[2].cpu().numpy())
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=(*load_stack(probe),camera())
    nets={tag+'_posterior'+('_trial'if probe else ''):load_actor(tag,probe)for tag in tags}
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

