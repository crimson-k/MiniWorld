"""Pair an unchanged C continuation and an RGB edge continuation without mutating C."""
import json,os,re,sys,subprocess as sp,time,tempfile
from pathlib import Path
src=Path(os.environ['C'])
base=Path(os.environ['trbase'])
work=Path(os.environ['trial'])
ck,=src.glob('*_step_00004000.pt')
def run(path,edge,probe):
    cfg=json.loads((src/'launch.json').read_text())
    args=cfg['args']
    i=args.index('--vae_device_index')
    del args[i:i+2]
    for k,v in [('output_dir',path),('pause_file',path/'pause.request'),('log_every',1),('num_workers',2)]:
        args[args.index('--'+k)+1]=str(v)
    args+=['--local_appearance','--paired_seed','42','--resume','--max_train_steps','4001' if probe else '4030']
    if edge:
        args+=(['--edge_probe'] if probe else ['--edge_weight',str(json.loads((work/'local_calibration.json').read_text())['lambda'])])
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    config={k:cfg[k] for k in ('dataset','training_trajectories','holdout_trajectories','global_batch','train_rgb_frames','latent_frames','training_speed_profile','action_digest','action_type','micro_batch','gradient_accumulation','checkpoint_stride','mode','object_recon_weight','shared_window_seed','render_latent_cache')}
    config.update(args=args,source=str(ck),resume_step=4000,session=path.name,gpus=[gpu],dit_gpu=gpu,vae_gpu=gpu,save_steps=[4001 if probe else 4030],edge_trial=edge)
    (path/'launch.json').write_text(json.dumps(config,indent=2))
    (path/ck.name).symlink_to(ck)
    env=dict(os.environ,PYTHONPATH=os.getcwd(),PATH='/home/fangxuebin/.conda/envs/BWM/bin:'+os.environ['PATH'])
    cmd=[sys.executable,'-m','miniworld.train',*args]
    if probe:
        env['PROBE_STATS']=str(work/(name+'_peak.json'))
        cmd=[sys.executable,os.environ['dc']+'/measure.py',*cmd]
    log=work/(name+'_probe.log') if probe else path/'train.log'
    with log.open('w') as f:
        sp.run(cmd,stdout=f,stderr=sp.STDOUT,env=env,check=True)
    if probe:
        report=json.loads(Path(env['PROBE_STATS']).read_text())
        print(report)
        assert report['exit']==0 and min(report['min_free_MiB'])>1500
        if edge:
            line,=[l for l in log.read_text().splitlines() if l.startswith('[EdgeProbe]')]
            print(line)
            (work/'local_calibration.json').write_text(json.dumps({k:float(v) for k,v in re.findall(r'(\w+)=([-+.0-9e]+)',line)}))
    else:
        print('saved',list(path.glob('*_step_00004030.pt')))
name,phase=sys.argv[1:]
assert name in ['local'] and phase in ['probe','train']
if phase=='probe':
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        run(Path(tmp),name=='local',True)
else:
    path=base/('run_20261215_pair_'+name)
    path.mkdir(exist_ok=False)
    run(path,name=='local',False)

