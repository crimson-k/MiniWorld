"""Run each complete development trajectory, and then apply the unchanged local metric."""
from causal_frame_memory import *
from score_closed_dev import run as score,area
from common import S, video_write
import json,time,sys
def main(tags,probe):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    models=infer_system()
    variants={n+'_video'+('_trial'if probe else ''):restore(n,probe) for n in tags}
    for v in variants:(root/v).mkdir(exist_ok=False)
    items={(t['task'],t['episode'])for t in json.loads((area/'development_inputs.json').read_text())}
    samples=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in items],key=length,reverse=True)
    assert len(samples)==8
    t=time.monotonic()
    for r in samples[:1 if probe else 8]:
        with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as z:
            assert z['task']==r['task'] and z['episode']==r['source_episode_index']
            signals=infer_context(r,models,z['bgr'])
        for name,net in variants.items():
            frames=scene_memory(net,signals,probe)
            video_write(root/name/(key(r)+'.mp4'),frames)
        print('sealed',key(r),round(time.monotonic()-t,3))
        del signals
    del models
    for name in variants:
        score(name,probe)
        print('scored',name)
if __name__=='__main__':main([a for a in sys.argv[1:]if a!='--probe'],'--probe'in sys.argv)

