"""Recreate RGB before the original B video encoding, using exactly its official
per-video seeds and validating byte-for-byte agreement against each dev video.
The rendered commands, step and inference code match the existing development run.
"""
import os,sys,json
from pathlib import Path
from rgb_io import rows,key,pred,X,O,sha,length
import numpy as np
def src(step):
    assert step in ('3000','4000')
    return Path(os.environ['mem'])/('train_render'+step)
def store(step):
    return Path(os.environ['scene']).parent/"surface_train_20261216"/("command_palette_B"+step)
def inspect(step,rank):
    base=src(step)
    x=json.loads((base/('dev_worker'+str(rank)+'.json')).read_text())
    assert x['kind']=='B' and x['mode']=='dev'
    args=x['args'];assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert not any(t in args for t in ('--appearance_reference','--asset_contours','--joint_guidance_strength','--joint_target_root'))
    assert args[args.index('--seed')+1]=='42'
    j=args.index('--appearance_keys')+1
    ids=set(args[j:]);samples=[]
    for r in rows("dev"):
        name=r['task']+'/'+str(r['source_episode_index'])
        if name in ids:
            assert r['split']=='train'
            samples.append((name,r))
    assert len(samples)==len(ids)
    return args[:j-1],samples
def launch(step,rank,probe):
    base=src(step);dest=store(step)
    dest.mkdir(exist_ok=True)
    a,selected=inspect(step,rank)
    selected=sorted(selected,key=lambda v:length(v[1]),reverse=True)
    if probe:selected=selected[:1]
    m=[name for name,r in selected if not (dest/(key(r)+'.npz')).exists()]
    if m:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=dest,prefix='train_palette_') as path:
            out=Path(path)
            a[a.index('--sample_dir')+1]=str(out)
            a+=['--appearance_cache_output',str(dest),'--appearance_keys',*m]
            sys.argv=['miniworld.sample',*a[3:]]
            from miniworld import sample
            sample.main()
            for name,r in selected:
                if name not in m:continue
                assert sha(pred(base,r))==sha(pred(out,r)),key(r)
                fn=dest/(key(r)+'.npz')
                with np.load(fn)as t:
                    assert int(t['episode'])==r['source_episode_index'] and t['task']==r['task']
                    assert t['bgr'].shape==(length(r),240,320,3)
                with fn.with_suffix('.json').open('x')as f:json.dump(dict(reference=sha(pred(base,r)),observed=sha(fn)),f)
    for name,r in selected:
        path=dest/(key(r)+'.npz')
        m=json.loads(path.with_suffix('.json').read_text())
        assert m['reference']==sha(pred(base,r)) and m['observed']==sha(path)
    print("reproduced",step,rank,len(selected),"development videos byte-exact")
if __name__=='__main__':launch(sys.argv[1],int(sys.argv[2]),'--probe'in sys.argv)

