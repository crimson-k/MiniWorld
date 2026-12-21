"""Recover a verifiable, original predecoder feature stream from fitting pairs only."""
from rgb_io import key,length,rows,sha,pred,O,X
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,os,json
base=Path(os.environ["scene"]).parent/"surface_train_20261216"
raw=base/"generator_states"
def records(rank,section):
    assert rank in "0123" and section in "12"
    src=X/'train_C4000'/('r'+section+'__'+rank+'_roll.jsonl')
    pool=list(map(json.loads,src.read_text().splitlines()))
    fit=set(map(key,rows('fit')))
    assert all(z["split"]=="train" and key(z)in fit for z in pool)
    assert len(pool)==(36 if section=="1" else 48)
    return src,pool
def main(rank,section,index,count,probe):
    import numpy as np
    if probe:
        section=max('12',key=lambda q:max(map(length,records(rank,q)[1])))
    src,pool=records(rank,section)
    work=sorted(pool,key=length,reverse=True)
    work=work[:1] if probe else work[index:index+count]
    assert len(work)>0
    args=json.loads((O/'4000step'/'C'/'launch.json').read_text())['args']
    assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert args[args.index('--history_len')+1]=='1' and args[args.index('--seed')+1]=='42'
    assert not any(k in args for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    raw.mkdir(exist_ok=True)
    def check(d,r):
        name=key(r)
        digest=sha(pred(X/'train_C4000',r))
        if d is None:
            assert json.loads((raw/(name+'.json')).read_text())['matched']==digest
        else:
            assert sha(pred(d,r))==digest,('different rendering',name)
        f=raw/(name+'.npz')
        with np.load(f,allow_pickle=False)as z:
            assert z['episode']==r['source_episode_index'] and z['task']==r['task']
            assert z['latent'].shape==(1,48,(length(r)+3)//4,15,20) and z['bgr'].shape==(length(r),240,320,3)
        if d is not None:
            report=dict(matched=digest,seed=42,manifest=src.name,index=pool.index(r),gen_hash=sha(f))
            with (raw/(name+'.json')).open("x")as f:json.dump(report,f)
    missing=[]
    for r in work:
        if (raw/(key(r)+'.npz')).exists():check(None,r)
        else:missing.append(r)
    print('needed',len(missing),'largest',max(map(length,work)),flush=True)
    if not missing:return
    with TemporaryDirectory(dir=base,prefix="train_state_validation_")as scratch:
        dest=Path(scratch)
        def fix(k,v):args[args.index('--'+k)+1]=str(v)
        fix('sample_dir',dest);fix('dataset_metadata_path',src);fix('sample_num_videos',len(pool))
        args+=['--robotwin_work_queue','--appearance_cache_output',str(raw),'--appearance_train_pairs','--appearance_keys']
        args.extend([r['task']+'/'+str(r['source_episode_index']) for r in missing])
        sys.argv=['miniworld.sample',*args[3:]]
        from miniworld import sample
        sample.main()
        for r in missing:check(dest,r)
    print('Verified exact training examples',len(work))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),'--probe'in sys.argv)

