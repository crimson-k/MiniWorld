"""Seal the full development videos, then send them unchanged to the independent scorer."""
from decode_neural_layers import *
from common import S,video_write
from score_closed_dev import run as score,area
import json,sys,time
def run(tags,probe):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    models=load_stack(probe)
    nets={tag+'_material_layers'+('_trial'if probe else ''):load_object(tag,probe)for tag in tags}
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

