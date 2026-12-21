"""Canonical memory training from official MiniWorld DROID. Use the regular MiniWorld optimizer, windows and sampler."""
import os,sys,json,shutil,time
from pathlib import Path
import torch
from miniworld import train
from miniworld import render_cache

end=int(sys.argv[1])
assert end in (3000,4000)
launch=json.loads((Path(os.environ['out'])/'4000step/B/launch.json').read_text())
ck=Path(launch['checkpoint'])
folder=Path(os.environ['run'])
cfg=json.loads((ck.parent/'launch.json').read_text())
group=os.getenv('CANONICAL_PERCENT')
if group:
    assert group in ('05','10','20') and folder.name.endswith('grad'+group)
    calibration=json.loads((Path(os.environ['GRAD_CALIBRATION'])/'locked.json').read_text())
    weights=calibration['groups'][str(int(group))]['weights']
else:
    weights=[.01,.01]
args=cfg['args'].copy()
del args[args.index('--vae_device_index'):args.index('--vae_device_index')+2]
for k,v in [('output_dir',folder),('pause_file',folder/'pause.request'),('log_every',1),('num_workers',1 if group else 2)]:
    args[args.index('--'+k)+1]=str(v)
args+=['--paired_seed','42','--canonical_dir',os.environ['MW_BANK_INPUTS'],'--canonical_recon',str(weights[0]),'--canonical_corr',str(weights[1])]
assert Path(cfg['pretrained']).is_file()
assert cfg['init']==['--load_pretrained',cfg['pretrained'],'--robotwin_action_init','expand']
os.environ["MW_RENDER_CACHE"]=cfg['render_latent_cache']
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
params={k:cfg[k] for k in ('dataset','training_trajectories','holdout_trajectories','global_batch','train_rgb_frames','latent_frames','training_speed_profile','action_digest','action_type','micro_batch','gradient_accumulation','checkpoint_stride','mode','shared_window_seed','render_latent_cache')}
params.update(args=args,pretrained=cfg['pretrained'],init=cfg['init'],session=folder.name,gpus=[gpu],dit_gpu=gpu,vae_gpu=gpu,save_steps=[3000,4000],canonical_memory='canonical_rgb_fk14_v1',probe_updates=2)
if group:
    params.update(gradient_target_per_loss=int(group)/100,calibration_step=calibration['step'],canonical_weights=weights,
                  calibration=str(Path(os.environ['GRAD_CALIBRATION'])/'locked.json'),paired_shuffle_seed=42)
    print('From official pretrain, calibrated weights (recon,corr)',weights,flush=True)
assert shutil.disk_usage(ck.parent).free>32*1024**3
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

micro=0
oldcache=render_cache.cached_render
def capture(vae,windows,device):
    global micro
    micro+=1
    if group and micro in (1,17):
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    if micro==17:
        avail,shm,gpu_free=memory()
        peak=torch.cuda.max_memory_reserved()//1048576
        print('probe passed two optimizer steps. Host, shm, CUDA free and CUDA peak MiB:',avail,shm,gpu_free,peak,flush=True)
        assert avail>9500 and shm>3000 and gpu_free>3400 and shutil.disk_usage(folder).free>28*1024**3
        flag=folder/('passed_'+str(end))
        flag.write_text(json.dumps(dict(host=avail,shm=shm,free=gpu_free,peak=peak)))
        if end==3000:
            while not (folder/'release').is_file():time.sleep(1)
        print('Memory pilot complete, training to',end,flush=True)
    return oldcache(vae,windows,device)
render_cache.cached_render=capture

sys.argv=['miniworld.train',*args]
train.main()
assert len(list(folder.glob(f'*_step_{end:08d}.pt')))==1
