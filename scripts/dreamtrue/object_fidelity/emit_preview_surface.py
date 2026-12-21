"""Run a causal preview refiner on eight train-dev clips. Inference cannot access labels or future observations."""
from score_closed_dev import run as evaluate,area,root
from emit_surface import tensor
from preview_surface_flow import PreviewFlow
from rgb_io import rows,key,D,read_video,robot,length
from common import video_write,S
import torch,os,time,json,sys,numpy as np
from pathlib import Path

@torch.inference_mode()
def emit(net,r,steps):
    n=length(r)
    first=tensor(read_video(D/r['video'],[0]))
    arm=tensor(robot(r,range(n)))
    packet=S/'native_dev_4000'/'raw'/(key(r)+'.npz')
    with np.load(packet)as f:
        assert f['episode']==r['source_episode_index']and str(f['task'])==r['task']
        x=tensor(f['bgr'])
    assert len(x)==n
    out=[]
    for i in torch.arange(n,device='cuda').split(16):
        with torch.autocast('cuda',torch.bfloat16):
            y=net.integrate(x[i],first.expand(len(i),-1,-1,-1),arm[i],x[(i-1).clamp_min(0)],steps)
        out.append(y.clamp(0,1))
    v=torch.cat(out,0)
    assert torch.isfinite(v).all()
    return v.mul(255).round().permute(0,2,3,1).byte().cpu().numpy()

def run(tag,steps,pilot):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    variant=tag+'_'+str(steps)+('_trial' if pilot else '')
    unit={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    selected=[r for r in rows('dev') if (r['task'],r['source_episode_index']) in unit]
    assert len(selected)==8
    chk=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert set(chk['keys'])==set(map(key,rows('fit'))) and not set(chk['keys'])&set(map(key,rows('dev')+rows('test')))
    model=PreviewFlow().cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(chk['model'])
    (root/variant).mkdir(exist_ok=False)
    start=time.monotonic()
    for r in sorted(selected,key=length,reverse=True)[:1 if pilot else 8]:
        video_write(root/variant/(key(r)+'.mp4'),emit(model,r,steps))
        print('sealed',key(r),round(time.monotonic()-start,2),flush=True)
    del model
    evaluate(variant,pilot)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--probe'in sys.argv)

