"""Start one 12.12 MiniWorld job after a full-batch preflight, same GPU placement."""
import json,os,sys,subprocess as sp,time,shutil,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
mode=sys.argv[1]
dest=Path(sys.argv[2])
ids=sys.argv[3]
out=dest
resume_memory = mode == 'resume_memento'
surface = mode in ('surface_pretrained','resume_surface')
resume_full = mode in ('resume_full','resume_surface')
if surface:mode='full_pretrained'
resume_commands = mode == 'resume_commands'
resuming = resume_memory or resume_full or resume_commands
if resume_commands:
    mode = 'commands'
if resume_full:
    mode = 'full_pretrained'
memory = resume_memory or mode == 'memento_pretrained'
if memory:
    sys.path.insert(0, str(Path.cwd()))
    from miniworld.object_memory import VERSION
    mode = 'full_pretrained'
repo=Path.cwd()
base=json.loads((Path(os.environ['r'])/'launch.json').read_text())
argv=base['args'][:]
if surface and not resuming:
    # The reference is the render-only group's launch description, never its weights.
    assert base['mode']=='full_pretrained' and '--dreamtrue' in argv
    argv=argv[:argv.index('--dreamtrue')]
    argv+=['--surface_dir',os.environ['objdir']]
def opt(args,key,val):
    args[args.index('--'+key)+1]=str(val)
workers=int(os.getenv('MW_WORKERS',2))
micro=int(os.getenv('MW_MICRO',4))
stride=int(os.getenv('MW_STRIDE',0))
opt(argv,'num_workers',workers)
opt(argv,'batch_size',micro)
opt(argv,'gradient_accumulation_steps',16//micro)
opt(argv,'output_dir',out)
opt(argv,'pause_file',out/'pause.request')
if surface:
    opt(argv,'log_every',5)
else:
    argv+=['--log_every','5']
start=0 if mode in ('commands','full_pretrained') else 3000
dataset=Path(os.environ.get('data',base['dataset']))
stat=dataset/'stat.json'
if json.loads(stat.read_text()).get("action_type")!="robotwin_joint_commands_v2":
    raise ValueError("Prepare command-only data before starting training")
stats=json.loads(stat.read_text())
expected=stats['dataset_split']['train']
digest=hashlib.sha256(stat.read_bytes()).hexdigest()
if micro<1 or 16%micro or mode not in ('commands','full','lora','full_pretrained'):
    raise ValueError("Invalid mode or incompatible micro batch")
if start:
    checkpoint=Path(os.environ['base'])
    config_file=checkpoint.parent/'launch.json'
    parent=json.loads(config_file.read_text())
    if (parent.get('action_digest')!=digest or parent.get('mode')!='commands'
        or not checkpoint.name.endswith('_step_00003000.pt')):
        raise ValueError("Use the new 3000-step command base from the very same training set")
if not resuming and (any(out.glob("*.pt")) or (out/"launch.json").exists()):
    raise ValueError("Use a new directory for this experiment")
opt(argv,'expected_train_episodes',expected)
opt(argv,'max_epochs',max(int(argv[argv.index('--max_epochs')+1]),(4000*16+expected-1)//expected+1))
opt(argv,'action_stat_path',stat)
opt(argv,'data_root',dataset)
opt(argv,'dataset_metadata_path',dataset/'metadata_train.jsonl')
if not start:
    init=['--load_pretrained',base['pretrained'],'--robotwin_action_init','expand']
    if mode=='full_pretrained':
        argv+=['--dreamtrue','full','--dreamtrue_frames',os.environ['dc']+'/frames_fk']
else:
    init=[]
    argv+=['--dreamtrue',mode,'--dreamtrue_base',os.environ['base'],'--dreamtrue_frames',os.environ['dc']+'/frames_fk']
    if mode=='lora':
        argv.remove('--use_muon')
        opt(argv,'lr','2e-4')
gpus=list(map(int,ids.split(',')))
env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=ids,
         PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONUNBUFFERED='1',
         OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',TORCHINDUCTOR_COMPILE_THREADS='2',
         PATH='/home/fangxuebin/.conda/envs/BWM/bin:'+os.environ['PATH'])
env['PYTHONPATH']=str(repo)
train=[os.environ['py'],'-m','miniworld.train']
config={k:base[k] for k in ('dataset','training_trajectories','holdout_trajectories','global_batch','train_rgb_frames','latent_frames','training_speed_profile')}
config.update(dataset=str(dataset),training_trajectories=expected,holdout_trajectories=stats['dataset_split']['test'],
              action_digest=digest,action_type=stats['action_type'],session=out.parent.name,gpus=gpus,dit_gpu=gpus[0],vae_gpu=gpus[1],
              micro_batch=micro,gradient_accumulation=16//micro,checkpoint_stride=stride,
              args=argv,init=init,mode=mode,pretrained=base['pretrained'] if not start else os.environ['base'],
              save_steps=[3000,4000] if not start else [4000])
if resuming:
    config=json.loads((out/'launch.json').read_text())
    expected_mode = 'commands' if resume_commands else ('memento_pretrained' if resume_memory else 'full_pretrained')
    if surface:expected_mode='surface_pretrained'
    assert config["mode"]==expected_mode and config["action_digest"]==digest
    if resume_memory and config.get("object_memory") != VERSION:
        raise ValueError("Cannot resume a different memory architecture")
    assert config["gpus"]==gpus and config["global_batch"]==16
    assert config["micro_batch"]*config["gradient_accumulation"]==16
    assert not resume_full or not config.get('object_memory')
    status_before = (out/"status.txt").read_text().strip()
    # A missing VAE can abort the second launch before the first update.
    relocated = config.get("vae_relocated_from")
    recovering = (status_before == "training failed 1" and relocated and
                  relocated in (out/"train.log").read_text().splitlines()[-1])
    assert (status_before == "paused" or recovering) and not (out/"pause.request").exists()
    argv=config["args"]
    opt(argv,"num_workers",workers)
    latest=max(out.glob("epoch_*_step_*.pt"), key=lambda p:int(p.stem.split('_')[-1]))
    start=int(latest.stem.split('_')[-1])
    assert start<4000
    if recovering:
        assert start == 3000 and Path(argv[argv.index('--vae_checkpoint')+1]).is_file()
    config['resume_step']=start
    if resume_memory:
        config['memory_decoder']='sequential_rgb'
    config['resume_from_micro_batch']=config['micro_batch']
    config.update(micro_batch=micro, gradient_accumulation=16//micro)
    opt(argv,'batch_size',micro)
    opt(argv,'gradient_accumulation_steps',16//micro)
    init=['--resume']

if os.getenv('MW_RENDER_CACHE'):
    assert mode == 'full_pretrained' and micro == 2
    config['render_latent_cache']=os.environ['MW_RENDER_CACHE']
elif config.get('render_latent_cache'):
    env['MW_RENDER_CACHE']=config['render_latent_cache']

if os.getenv("MW_WINDOW_SEED"):
    assert (resuming or surface) and config.get("render_latent_cache")
    seed = int(os.environ["MW_WINDOW_SEED"])
    if config.setdefault("shared_window_seed", seed) != seed:
        raise ValueError("Refusing to change an existing window schedule")
    config.setdefault("shared_windows_from_step", start + 1)

def status(msg):
    print(msg,flush=True)
    (out/'status.txt').write_text(msg+'\n')
def free():
    mem=int(next(line.split()[1] for line in open('/proc/meminfo') if line.startswith('MemAvailable:')))//1024
    gpu=list(map(int,sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()))
    return [mem,shutil.disk_usage('/dev/shm').free//2**20,*[gpu[g] for g in gpus]]
def launch():
    initial=free()
    print('Available MiB RAM, shm, DiT, VAE:',initial)
    required=[18000 if mode=='full_pretrained' else (14500 if start else 11500),
              4500,(75000 if mode=='full_pretrained' else 65000) if micro==4 else 41000,13000]
    if any(a<b for a,b in zip(initial,required)):
        status('waiting for preflight capacity')
        return 75
    status('preflight')
    with TemporaryDirectory(prefix='preflight_',dir=out) as d:
        path=Path(d)
        (path/'launch.json').write_text(json.dumps(config))
        args=argv[:]
        opt(args,'output_dir',path)
        opt(args,'pause_file',path/'pause.request')
        opt(args,'log_every',1)
        if resuming:
            (path/latest.name).symlink_to(latest.resolve())
        elif memory:
            args+=['--calibrate_object_recon']
        if surface and not resuming:
            args+=['--surface_probe']
        if mode=='full_pretrained':
            # Overlap the two-step memory probe with rendering. Never change the
            # official sampler, action statistics, or mix in held-out sequences.
            frames=Path(os.environ['dc'])/'frames_fk'
            rows=[json.loads(l) for l in (dataset/'metadata_train.jsonl').read_text().splitlines()]
            ready=[x for x in rows if (frames/(x['task']+'__'+str(x['episode_index'])+'.npy')).is_file()]
            if len(ready)<expected:
                assert len(ready)>=64
                subset=path/'probe_train.jsonl'
                subset.write_text(''.join(json.dumps(x)+'\n' for x in ready[:64]))
                opt(args,'dataset_metadata_path',subset)
                opt(args,'expected_train_episodes',64)
        prefix=f'cache_{start}_' if config.get('render_latent_cache') else ('resume_' if resuming else '')
        env['PROBE_STATS']=str(out/(prefix+'memory_probe.json'))
        probe_log=out/(prefix+'probe.log')
        with open(probe_log,'w') as log:
            rc=sp.call([sys.executable,os.environ['dc']+'/measure.py',*train,*args,*init,
                        '--max_train_steps',str(start+2)],env=env,stdout=log,stderr=sp.STDOUT)
        report=json.loads(Path(env['PROBE_STATS']).read_text())
        print(report,flush=True)
        if rc or not (path/'last.pt').exists():
            status('preflight failed '+str(rc))
            return 1
        report['saved_bytes']=sum(f.stat().st_size for f in path.glob('*.pt'))
        assert report['saved_bytes']>1_000_000_000
        assert ('global_step='+str(start+2)+' ') in probe_log.read_text()
        config['cache_memory_probe' if config.get('render_latent_cache') else ('resume_memory_probe' if resuming else 'startup_memory_probe')]=report
        if surface and not resuming:
            lines=probe_log.read_text().splitlines()
            record=next(x for x in lines if '[EdgeProbe]' in x)
            coeff=float(record.split('lambda=')[-1])
            assert coeff>0 and len([x for x in lines if '[Surface]' in x])>=2
            argv.extend(['--surface_weight',str(coeff)])
            spec=json.loads((Path(os.environ['objdir'])/'train.json').read_text())
            config.update(mode='surface_pretrained',surface_dir=os.environ['objdir'],
                          surface_parents=spec['parents'],surface_version=spec['version'],
                          gradient_calibration=record,surface_weight=coeff)
            print(record,flush=True)
        if memory and not resume_memory:
            lines=probe_log.read_text().splitlines()
            record=next(line for line in lines if '[MemoryProbe]' in line)
            coefficient=float(record.split('lambda=')[-1])
            assert coefficient>0 and len([x for x in lines if '[ObjectMemory]' in x])>=2
            argv.extend(['--object_recon_weight',str(coefficient)])
            config.update(mode='memento_pretrained',object_memory=VERSION,
                          memory_train='strict_previous_gt_chunks',memory_eval='completed_generated_chunks',
                          gradient_calibration=record,object_recon_weight=coefficient)
            print(record,flush=True)
        if min(report['min_free_MiB'][:2])<1200:
            status('preflight memory pressure')
            return 1
    (out/'launch.json').write_text(json.dumps(config,indent=2)+'\n')
    env.pop('PROBE_STATS',None)
    if os.getenv('PREFLIGHT_ONLY'):return 0
    if mode=='full_pretrained':
        import numpy as np
        status('checking training renders')
        manifest=json.loads((frames/'commands.json').read_text())
        assert manifest['stats']==digest and len(rows)==expected
        deadline=time.monotonic()+1500
        for row in rows:
            name=row['task']+'__'+str(row['episode_index'])+'.npy'
            assert manifest['actions'][name]==hashlib.sha256((dataset/row['action']).read_bytes()).hexdigest()
            while not (frames/name).is_file():
                if time.monotonic()>deadline:
                    raise TimeoutError(name)
                time.sleep(3)
            a=np.load(frames/name,mmap_mode='r')
            assert a.shape==(row['raw_length'],240,320,4) and a.dtype==np.uint8
        print('Verified training renders:',len(rows),flush=True)
    if any(a<b for a,b in zip(free(),report['peak_delta_MiB'])):
        status('capacity changed after preflight')
        return 75
    for step in config['save_steps']:
        if step<=start: continue
        status('training to '+str(step))
        extra=init if step==config['save_steps'][0] else ['--resume']
        with open(out/'train.log','a') as log:
            proc=sp.Popen([*train,*argv,*extra,'--max_train_steps',str(step)],env=env,stdout=log,stderr=sp.STDOUT)
            (out/'train.pid').write_text(str(proc.pid))
            rc=proc.wait()
        if rc:
            status('paused' if rc==75 else 'training failed '+str(rc))
            return rc
        assert any(f.stat().st_size>1000000000 for f in out.glob('epoch_*_step_%08d.pt'%step))
    status('completed 4000')
    return 0
sys.exit(launch())
