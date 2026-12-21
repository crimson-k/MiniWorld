"""Deterministic test of the causal image-formation network, with untouched scoring.
Allow parallel shards to be started by the user. Forecast length and row order are fixed.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from apply_registered_colour import *
from infer_first_kernel import restore as restore_kernel,emit as emit_kernel
from sample_actor_view import addr
from pathlib import Path
from texture_footprint import trained
import subprocess
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
def model(tag):
    if tag.startswith('kernel')or tag in ('composeOnce','unchangedPhoto'):
        return restore_kernel(tag),emit_kernel
    return restore(tag),emit
def run(step,tags,probe,full,view=False):
    from score_closed_dev import area
    deterministic()
    models=restore('associagram_3200'),canvas('litArmatlas_4200')
    dev=sorted(rows('dev'),key=length,reverse=True)
    assert len(dev)==48
    if not full:
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    suffix='_slope'+step+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:(trained(tag),emit) for tag in tags}
    for t in nets:(root/t).mkdir(exist_ok=False)
    start=time.monotonic()
    for i,r in enumerate(dev[:1 if probe else len(dev)]):
        packet,trace=frozen(r,step)
        for name,(net,predict) in nets.items():
            out=predict(models[0],packet,models[1],trace,net)
            if probe:
                copy=predict(models[0],packet,models[1],trace,net)
                assert np.array_equal(out,copy),name
            video_write(root/name/(key(r)+'.mp4'),out)
        if i%4==0:print('sealed',i,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
        del packet,trace
    del models,nets,net
    torch.cuda.empty_cache()
    env=os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG",None)
    scorer='score_development_full' if full else 'score_closed_dev'
    for name in [tag+suffix for tag in tags]:
        print(name)
        subprocess.run([sys.executable,'-c',f'from {scorer} import run;run({name!r},{bool(probe)!r})'],check=True,env=env)
if __name__=='__main__':run(sys.argv[1],[t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

