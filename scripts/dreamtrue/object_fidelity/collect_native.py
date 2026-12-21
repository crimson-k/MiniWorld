"""Cache only training-pair native latent predictions for an appearance-memory experiment."""
from pathlib import Path
from rgb_io import rows,key,pred,X,O,sha
import os,sys,json

def main():
    step,rank,phase=sys.argv[1:4]
    split=sys.argv[4] if len(sys.argv)>4 else "fit"
    assert split in ("fit","dev")
    assert step in ('3000','4000') and rank in '0123' and phase in ('probe','fit')
    run=Path(os.environ['mem'])/(('train_' if split=='fit' else 'train_dev_')+'native_C'+step)
    raw=Path(os.environ['mc'])/(('native_train_'if split=='fit' else 'native_dev_')+'C'+step)
    args=json.loads((O/(step+'step')/'C'/'launch.json').read_text())['args']
    assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert args[args.index('--history_len')+1]=='1' and args[args.index('--seed')+1]=='42'
    assert not any(k in args for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    train={key(r)for r in rows(split)}
    source=X/('train_C'+step)/(('h0' if step=='3000' else ('r0' if rank=='0' else 's0'))+'__'+rank+'_roll.jsonl')
    pool=list(map(json.loads,source.read_text().splitlines()))
    assert all(z['split']=='train'for z in pool)
    work=[r for r in pool if key(r) in train]
    assert len(work)==([22,21,26,27] if split=='fit' else [14,15,10,9])[int(rank)]
    if phase=='probe':work=[max(work,key=lambda r:r['raw_length'])]
    def fix(k,v):args[args.index('--'+k)+1]=str(v)
    run.mkdir(exist_ok=True)
    raw.mkdir(exist_ok=True)
    fix('sample_dir',run)
    fix('dataset_metadata_path',source)
    fix('sample_num_videos',len(pool))
    args+=['--robotwin_work_queue','--appearance_cache_output',str(raw),'--appearance_train_pairs','--appearance_keys']
    args.extend([r['task']+'/'+str(r['source_episode_index']) for r in work])
    config=dict(kind='C',args=args,phase=phase,train_keys=[key(r)for r in work])
    (run/(phase+'_'+rank+'.json')).write_text(json.dumps(config,indent=2))
    sys.argv=['miniworld.sample',*args[3:]]
    from miniworld import sample
    sample.main()
    for r in work:
        assert (raw/(key(r)+'.npz')).is_file()
        assert sha(pred(run,r))==sha(pred(X/('train_C'+step),r)),key(r)
    print('EXACT clips',len(work))
if __name__=='__main__':main()
