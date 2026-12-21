"""Re-execute only frozen B on the untouched benchmark split. No downstream scoring here.
Guarantee raw-pixel provenance with a byte match to all independently archived B videos.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,os,numpy as np
from rgb_io import D,O,key,rows,length,sha,pred
def rawB(step):
    return Path(os.environ['scene'])/('baseline_fields_'+step)
def config(step):
    assert step in ('3000','4000')
    root=O/(step+'step')/'B'
    settings=json.loads((root/'launch.json').read_text())
    args=settings['args']
    assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert not set(args).intersection(('--appearance_reference','--appearance_train_pairs','--asset_contours','--joint_guidance_strength','--joint_target_root','--episode_subset','--memory_probe'))
    pick=lambda k:args[args.index('--'+k)+1]
    assert pick('history_len')=='1' and pick('seed')=='42' and pick('sample_num_videos')=='120'
    assert pick('sample_dir')==str(root/'inference')
    assert pick('data_root')==str(D) and pick('dataset_metadata_path')==str(D/'metadata_test.jsonl')
    assert sha(D/'metadata_test.jsonl')==settings['metadata_sha256'] and sha(D/'stat.json')==settings['action_stat_sha256']
    assert pick('dreamtrue_frames')==str(Path(os.environ['dc'])/'frames_fk')
    assert pick('checkpoint').endswith('_step_'+step.zfill(8)+'.pt')
    return args,root/'inference'
def work(step,shard,n,probe):
    args,previous=config(step)
    pool=rows('test')
    assert len(pool)==120 and all(r['split']=='test' for r in pool)
    assert not set(r['pair']for r in pool).intersection(r['pair']for r in rows('fit')+rows('dev'))
    pending=pool[shard::n]
    assert pending and 0<=shard<n
    if probe:
        single=max(pending,key=length)
        shard,n=pool.index(single),120
        pending=[single]
    dest=rawB(step)
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest,prefix='source_')as t:
        path=Path(t)
        args[args.index('--sample_dir')+1]=str(path)
        args+=['--appearance_cache_output',t,'--robotwin_shard_count',str(n),'--robotwin_shard_index',str(shard)]
        if probe:args[args.index('--sample_num_videos')+1]=str(shard+1)
        sys.argv=['miniworld.sample',*args[3:]]
        from miniworld import sample
        sample.main()
        assert len(list(path.glob('*.npz')))==len(pending)
        for r in pending:
            u=key(r)
            assert sha(pred(path,r))==sha(pred(previous,r)),u
            f=path/(u+'.npz')
            with np.load(f)as z:
                assert int(z['episode'])==r['source_episode_index'] and z['task']==r['task']
                assert str(z['step'])==args[args.index('--checkpoint')+1]
                assert z['bgr'].shape==(length(r),240,320,3)
            b=dest/f.name
            if not probe:
                assert not b.exists()
                f.replace(b)
                with b.with_suffix('.json').open('x')as state:
                    json.dump(dict(reference=sha(pred(previous,r)),raw=sha(b),checkpoint=args[args.index('--checkpoint')+1]),state)
        print('byte matched',len(pending),'B',step,'index',shard,'of',n)
if __name__=='__main__':work(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),'--probe'in sys.argv)

