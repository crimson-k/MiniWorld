from emit_actor_layers import *
from temporal_reconstruction import flow_model,maps,stable
@torch.inference_mode()
def render_packets(models,r,data,methods,check=False):
    net,setup,raft=models
    info=inputs_for(r,setup)
    ref=info[0]
    x=batchval(render_actor(net,info,data))
    q,s=maps(raft,x,ref)
    for mode in methods:
        final=stable(x,ref,q,s,mode)
        if check:
            # Recompute the first prefix with no access to any later frame.
            yy=stable(x[:10],ref,q[:10],s[:10],mode)
            assert (final[:10]-yy).abs().amax()<1.e-6
            print(mode,'prefix verified','absolute change',float((x-final).abs().mean()),'live motion ratio',float(final.diff(dim=0).abs().mean()/x.diff(dim=0).abs().mean()))
        assert torch.isfinite(final).all()
        yield mode,byte(final.permute(0,2,3,1)).cpu().numpy()
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=(load_actor('actorVideo_2500',False),(reader(),load_cmd('motion_first_5100'),read_response('motorFull_3200')[0],ArmRenderer(),Fields()),flow_model())
    nets={tag:'motionProjection_'+tag+('_trial'if probe else '')for tag in tags}
    for tag in nets.values():(root/tag).mkdir(exist_ok=False)
    items={(z['task'],z['episode'])for z in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if (r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(work)==8
    start=time.monotonic()
    for r in work[:1 if probe else 8]:
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as src:
            assert src['episode']==r['source_episode_index']and str(src['task'])==r['task']
            data=src['bgr']
        assert len(data)==length(r)
        for name,frame in render_packets(models,r,data,nets,probe):
            tag=nets[name]
            video_write(root/tag/(key(r)+'.mp4'),frame)
        print('sealed',key(r),round(time.monotonic()-start,1))
    del models
    for tag in nets.values():
        score(tag,probe)
        print('variant',tag)
if __name__=='__main__':run([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

