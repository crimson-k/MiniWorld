"""Isolated B continuation. Use the regular MiniWorld optimizer, windows and sampler."""
import os,sys,json,shutil,time
from pathlib import Path
import torch
from miniworld import train
from miniworld.retrieve_clean_latent import DiffusionForcingDenoiser
from miniworld import render_cache

variant=sys.argv[1]
assert variant in ('flow','distill')
launch=json.loads((Path(os.environ['out'])/'4000step/B/launch.json').read_text())
ck=Path(launch['checkpoint'])
folder=ck.parent.parent/('run_20261218_bgram_train10_'+variant)
cfg=json.loads((ck.parent/'launch.json').read_text())
args=cfg['args'].copy()
del args[args.index('--vae_device_index'):args.index('--vae_device_index')+2]
for k,v in [('output_dir',folder),('pause_file',folder/'pause.request'),('log_every',1),('num_workers',2)]:
    args[args.index('--'+k)+1]=str(v)
args+=['--paired_seed','42','--resume','--max_train_steps','4010']
os.environ["MW_RENDER_CACHE"]=cfg['render_latent_cache']
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
params={k:cfg[k] for k in ('dataset','training_trajectories','holdout_trajectories','global_batch','train_rgb_frames','latent_frames','training_speed_profile','action_digest','action_type','micro_batch','gradient_accumulation','checkpoint_stride','mode','shared_window_seed','render_latent_cache')}
params.update(args=args,source=str(ck),resume_step=4000,session=folder.name,gpus=[gpu],dit_gpu=gpu,vae_gpu=gpu,save_steps=[4010],bgram_pilot=variant)
assert ck.is_file() and shutil.disk_usage(ck.parent).free>ck.stat().st_size*4
if not folder.exists():
    folder.mkdir()
    (folder/'launch.json').write_text(json.dumps(params,indent=2))
    (folder/ck.name).symlink_to(ck)
else:
    assert json.loads((folder/'launch.json').read_text())==params
    assert not list(folder.glob('*_step_00004010.pt'))
print('Training',folder,flush=True)

def memory():
    avail=int(next(s.split()[1] for s in open('/proc/meminfo') if s.startswith('MemAvailable:')))//1024
    return avail,shutil.disk_usage('/dev/shm').free//1048576,torch.cuda.mem_get_info()[0]//1048576
current=[]
micro=0
oldcache=render_cache.cached_render
def capture(vae,windows,device):
    global micro
    micro+=1
    if micro==9:
        avail,shm,gpu_free=memory()
        peak=torch.cuda.max_memory_reserved()//1048576
        print('probe passed first optimizer step. Host, shm, CUDA free and CUDA peak MiB:',avail,shm,gpu_free,peak,flush=True)
        assert avail>14000 and shm>3000 and gpu_free>3000 and shutil.disk_usage(folder).free>ck.stat().st_size*3
    current[:]=[vae,windows]
    return oldcache(vae,windows,device)
render_cache.cached_render=capture
if variant=='distill':
    from bgram_late_teacher import install
    install(DiffusionForcingDenoiser,current,folder)
sys.argv=['miniworld.train',*args]
train.main()
assert len(list(folder.glob('*_step_00004010.pt')))==1
