"""Render from a single observation and commanded motion. The video-conditioned ablation may read C."""
from frame_memory_inputs import *
from common import S,video_write
from link_materials import LinkMaterials
from score_closed_dev import run as score,area
import time,sys,json
def load_actor(tag,probe):
    state=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert not set(state['keys'])&set(map(key,rows('dev')+rows('test')))
    net=LinkMaterials(state['mode']=='movie').eval().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(state['model'])
    return net
@torch.inference_mode()
def inputs_for(r,system):
    locator,angles,motor,renderer,fields=system
    im=batchval(read_video(D/r['video'],[0]))
    first,top=anchor(locator,im,batchval(robot(r,[0])))
    m0=seed_mask(first,top)
    n=length(r)
    a=torch.from_numpy(arm_frames(r,range(n))).cuda()
    P,R,Q,U=command_infer(angles,(F.avg_pool2d(first,2),top.float(),a[None]))
    pose=torch.cat([P,Q.expand(n,-1),R.flatten(1),U[:,None]],1)
    motors=predict(motor,r,first,top)[1]
    tf=torch.tensor(motors[0].reshape(-1,20,3,4),device='cuda')
    cmd=batchval(renderer(motors,slice(None)))
    field=batchval(fields(motors,slice(None)))
    return im,m0,pose,tf,cmd,field
@torch.inference_mode()
def render_actor(model,info,forecast=None):
    im,m0,pose,tf,cmd,field=info
    assert model.video==(forecast is not None)
    x=batchval(forecast) if model.video else None
    result=[]
    for ids in torch.arange(len(cmd),device=cmd.device).split(8):
        frame=x[ids]if model.video else None
        prev=x[(ids-1).clamp_min(0)]if model.video else None
        with torch.autocast('cuda',torch.bfloat16):
            y=model(frame,im.expand(len(ids),-1,-1,-1),cmd[ids],prev,m0.expand(len(ids),-1,-1,-1),pose[ids],field[ids],tf[ids])[0]
        result.append(y.permute(0,2,3,1))
    z=torch.cat(result)
    assert torch.isfinite(z).all()
    return byte(z).cpu().numpy()
def run(tags,probe):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    system=(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields())
    variants={n+'_actor'+('_trial'if probe else ''):load_actor(n,probe) for n in tags}
    for v in variants:(root/v).mkdir(exist_ok=False)
    items={(t['task'],t['episode'])for t in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    t=time.monotonic()
    for r in work[:1 if probe else 8]:
        vals=inputs_for(r,system)
        for tag,net in variants.items():
            raw=None
            if net.video:
                with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as z:
                    assert z['task']==r['task'] and z['episode']==r['source_episode_index']
                    raw=z['bgr']
            frame=render_actor(net,vals,raw)
            video_write(root/tag/(key(r)+'.mp4'),frame)
        print('sealed',key(r),round(time.monotonic()-t,3))
        del vals
    del system
    for tag in variants:
        score(tag,probe)
        print('scored',tag)
if __name__=='__main__':run([t for t in sys.argv[1:]if t!='--probe'],'--probe'in sys.argv)

