"""Causal rendering with learned foreground visibility and initial camera evidence."""
from common import S,video_write
from surface_patches import batchval,addr,crop,reader
from causal_view_infer import packet
from infer_command_motion import cmd_packet,load_cmd,command_infer
from rgb_io import rows,key,length,read_video,robot,D
from score_closed_dev import run as score,area,root
from prepare_direct_crops import camera
from temporal_material import RegisteredViews,relative
from servo_fields import Fields
from infer_hand_response import read_response,predict
from infer_motion_observer import load_filter,sources,correct,load_model,estimate
import torch,numpy as np,json,time,sys

@torch.inference_mode()
def render(r,locator,angle,prior,model):
    obs=packet(r,locator)
    x,ref,top,base,_=obs
    if sys.argv[2].startswith('multi_axes'):center,R,first,conf=estimate(angle,obs)
    elif sys.argv[2].startswith('command_watch'):center,R,first,conf=correct(angle[2],sources(obs,*angle[:2]))
    else:center,R,first,conf=command_infer(angle,cmd_packet(r,locator))
    meta=torch.cat([center,first.expand(len(x),-1),R.flatten(1),conf[:,None]],1)
    with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as item:
        y=batchval(item['bgr'])
        assert item['episode']==r['source_episode_index'] and len(y)==len(x)
    observed=batchval(read_video(D/r['video'],[0]))
    file=root/'arm_dev'/(key(r)+'.npy')
    arm_info=json.loads((file.parent/'commands.json').read_text())
    from rgb_io import sha
    assert arm_info['actions'][file.name]==sha(D/r['action'])
    cmd=batchval(np.load(file)[:len(x)])
    m0=torch.zeros((1,240,320,1),device=y.device)
    m0[addr(base.long())]=ref[:,4:].permute(0,2,3,1)
    m0=m0.permute(0,3,1,2)
    motor,renderer=prior
    _,poses=predict(motor,r,ref,base)
    field=batchval(renderer(poses,slice(None)))
    tf=torch.from_numpy(poses[0].reshape(-1,20,3,4)).cuda()
    result=[]
    for ids in torch.arange(len(x),device=y.device).split(10):
        history=[]
        for lag in (4,12):
            j=(ids-lag).clamp_min(0)
            # t<lag had no preceding complete window in training.
            j=torch.where(ids>=lag,j,ids)
            T=relative(tf[ids],tf[j],meta[ids],meta[j])
            history.append((T,torch.cat([y[j],cmd[j]],1)))
        with torch.autocast('cuda',torch.bfloat16):
            frame=model(y[ids],observed.expand(len(ids),-1,-1,-1),cmd[ids],y[(ids-1).clamp_min(0)],m0.expand(len(ids),-1,-1,-1),meta[ids],field[ids],history)[0]
        result.append(frame.permute(0,2,3,1))
    v=torch.cat(result)
    assert torch.isfinite(v).all()
    return v.clamp_(0.,1.).mul_(255).round().byte().cpu().numpy()
def run(tag,pilot):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    wd=tag+'_'+sys.argv[2]+'_history'+('_trial'if pilot else '')
    state=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert not set(state['keys'])&set(map(key,rows('dev')+rows('test')))
    loc=reader(); motor,_=read_response('motorFull_3200');prior=(motor,Fields())
    kind=sys.argv[2]
    if kind.startswith('multi_axes'):angle=load_model(kind)
    elif kind.startswith('command_watch'):angle=(load_cmd('motion_first_5100'),load_model('multi_axes_7200'),load_filter(kind,pilot))
    else:angle=load_cmd(kind)
    net=RegisteredViews(state['mode']=='registered').cuda().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(state['model'])
    (root/wd).mkdir(exist_ok=False)
    keys={(x['task'],x['episode'])for x in json.loads((area/'development_inputs.json').read_text())}
    work=[r for r in rows('dev')if (r['task'],r['source_episode_index'])in keys]
    assert len(work)==8
    start=time.monotonic()
    for r in sorted(work,key=length,reverse=True)[:1 if pilot else 8]:
        img=render(r,loc,angle,prior,net)
        video_write(root/wd/(key(r)+'.mp4'),img)
        print('sealed',key(r),round(time.monotonic()-start,2))
    del loc,angle,prior,net
    score(wd,pilot)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

