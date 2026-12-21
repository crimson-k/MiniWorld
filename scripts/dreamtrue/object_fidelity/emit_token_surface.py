"""Re-use the exact recorded C generation job with optional dense spatial memory. Train-dev only."""
from pathlib import Path
from rgb_io import rows,key,pred,X,O,sha
import os,sys,json,torch
from token_surface import DenseSurface,output

def main():
    name,stepno,rank=sys.argv[1:4]
    dev48='--dev48'in sys.argv
    assert rank in '0123'
    probe=name.startswith('pilot')
    group='4000'
    area=Path(os.environ['localdir'])
    wd=output.parent/('tokens_'+name+'_'+stepno+('_dev48'if dev48 else ''))
    run=wd/'train_dev'
    raw=Path(os.environ['scene']).parent/'surface_train_20261216'/wd.name/'raw'
    args=json.loads((O/(group+'step')/'C'/'launch.json').read_text())['args']
    assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert args[args.index('--history_len')+1]=='1'and args[args.index('--seed')+1]=='42'
    base=args[args.index('--checkpoint')+1]
    assert not any(k in args for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    train={key(r)for r in rows('fit')}
    dev={key(r)for r in rows('dev')}
    assert not train&dev and len(train)==432 and len(dev)==48
    source=X/('train_C'+group)/(('r0' if rank=='0' else 's0')+'__'+rank+'_roll.jsonl')
    pool=list(map(json.loads,source.read_text().splitlines()))
    assert all(z['split']=='train'for z in pool)
    work=[r for r in pool if key(r)in dev]
    if not dev48:
        subset={(x['task'],x['episode'])for x in json.loads((area/'development_inputs.json').read_text())}
        work=[r for r in work if (r['task'],r['source_episode_index'])in subset]
    assert len(work)==([14,15,10,9]if dev48 else[1,3,2,2])[int(rank)]
    longest='--longest' in sys.argv
    if probe or longest:work=[max(work,key=lambda r:r['raw_length'])]
    def fix(k,v):args[args.index('--'+k)+1]=str(v)
    run.mkdir(exist_ok=True,parents=True)
    raw.mkdir(exist_ok=True,parents=True)
    fix('sample_dir',run)
    fix('dataset_metadata_path',source)
    fix('sample_num_videos',len(pool))
    args+=['--robotwin_work_queue','--appearance_cache_output',str(raw),'--appearance_train_pairs','--appearance_keys']
    args.extend([r['task']+'/'+str(r['source_episode_index']) for r in work])
    state=None if probe else torch.load(output/name/(stepno+'.pt'),map_location='cpu',weights_only=False)
    if state:
        assert set(state['keys'])==train and state['origin']==base and state['step']==int(stepno)
    config=dict(args=args,dev_keys=[key(r)for r in work],source=None if probe else str(output/name/(stepno+'.pt')))
    (run/(rank+('_longest' if longest else '')+'.json')).write_text(json.dumps(config,indent=2))
    sys.argv=['miniworld.sample',*args[3:]]
    from miniworld import sample
    original=sample.load_weights
    def install(weights,denoiser):
        original(weights,denoiser)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            new=DenseSurface(denoiser.net).cuda().eval().requires_grad_(False)
            if state:new.load_state_dict(state['weights'],strict=True)
    sample.load_weights=install
    sample.main()
    for r in work:
        assert (raw/(key(r)+'.npz')).is_file()
        p=pred(run,r);flat=wd/(key(r)+'.mp4')
        if not flat.exists():os.link(p,flat)
        if probe:assert sha(p)==sha(pred(X/('train_C'+group),r)),key(r)
    print('matched controls'if probe else 'sealed dev',len(work))
if __name__=='__main__':main()

