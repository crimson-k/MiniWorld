"""Bgram training from official MiniWorld DROID. Use the regular MiniWorld optimizer, windows and sampler."""
import os,sys,json,shutil,time
from pathlib import Path
import torch
from miniworld import train
from miniworld.retrieve_clean_latent import DiffusionForcingDenoiser
from miniworld import render_cache

end=int(sys.argv[1])
assert end in (3000,4000)
launch=json.loads((Path(os.environ['out'])/'4000step/B/launch.json').read_text())
ck=Path(launch['checkpoint'])
folder=Path(os.environ['run'])
cfg=json.loads((ck.parent/'launch.json').read_text())
args=cfg['args'].copy()
del args[args.index('--vae_device_index'):args.index('--vae_device_index')+2]
for k,v in [('output_dir',folder),('pause_file',folder/'pause.request'),('log_every',1),('num_workers',2)]:
    args[args.index('--'+k)+1]=str(v)
args+=['--paired_seed','42']
assert Path(cfg['pretrained']).is_file()
assert cfg['init']==['--load_pretrained',cfg['pretrained'],'--robotwin_action_init','expand']
os.environ["MW_RENDER_CACHE"]=cfg['render_latent_cache']
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
params={k:cfg[k] for k in ('dataset','training_trajectories','holdout_trajectories','global_batch','train_rgb_frames','latent_frames','training_speed_profile','action_digest','action_type','micro_batch','gradient_accumulation','checkpoint_stride','mode','shared_window_seed','render_latent_cache')}
params.update(args=args,pretrained=cfg['pretrained'],init=cfg['init'],session=folder.name,gpus=[gpu],dit_gpu=gpu,vae_gpu=gpu,save_steps=[3000,4000],bgram_teacher='late_clean_10pct_pretrained',probe_updates=1)
assert ck.is_file() and shutil.disk_usage(ck.parent).free>ck.stat().st_size*4
if not (folder/'launch.json').exists():
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'launch.json').write_text(json.dumps(params,indent=2))

else:
    assert json.loads((folder/'launch.json').read_text())==params
latest=train.find_latest_checkpoint(str(folder))
assert not latest or int(Path(latest).stem.split('_')[-1]) < end
assert end==3000 or latest
args=args+(['--resume'] if latest else cfg['init'])+['--max_train_steps',str(end)]
print('starting',latest or cfg['pretrained'],'target',end,flush=True)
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
        assert avail>10500 and shm>3000 and gpu_free>3000 and shutil.disk_usage(folder).free>ck.stat().st_size*3
    current[:]=[vae,windows]
    return oldcache(vae,windows,device)
render_cache.cached_render=capture
from bgram_late_teacher import install
install(DiffusionForcingDenoiser,current,folder)
sys.argv=['miniworld.train',*args]
train.main()
assert len(list(folder.glob(f'*_step_{end:08d}.pt')))==1
