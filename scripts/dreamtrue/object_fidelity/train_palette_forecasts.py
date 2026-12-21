"""Optional RGB-only auxiliary stream. Same B weights, render setup and original rolls.
No development/test row can be exported. Score functions are not imported.
"""
from collect_command_palette import inspect
from rgb_io import rows,key,length,sha
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,os,numpy as np
def store():
    return Path(os.environ['scene']).parent/'surface_train_20261216'/'fit_b_4000'
def groups(chunk,rank):
    p=Path(os.environ['ex'])/'train_C4000'
    name=('s'if chunk==0 and rank>0 else 'r')+str(chunk)+'__'+str(rank)+'_roll.jsonl'
    table={key(r):r for r in rows('fit')}
    assert len(table)==432
    dev={key(r) for group in ('dev','test')for r in rows(group)}
    assert not set(table)&dev
    urn=[]
    for line in (p/name).read_text().splitlines():
        r=json.loads(line)
        k=key(r)
        if k not in table:continue
        assert r['split']=='train' and k not in dev
        assert int(table[k]['source_episode_index'])==int(r['source_episode_index'])
        urn.append(r)
    if chunk==0:
        w=json.loads((Path(os.environ['mem'])/'train_native_C4000'/('fit_'+str(rank)+'.json')).read_text())
        assert set(map(key,urn))==set(w['train_keys'])
    return p/name,urn
def divide(chunk,rank):
    # Each source group is kept together, matching single-episode seeds on the original roll.
    path,allrows=groups(chunk,rank)
    return path,sorted(allrows,key=length,reverse=True)
def render(chunk,rank,probe):
    args,_=inspect('4000',rank)
    assert '--appearance_train_pairs'in args and '--dreamtrue_frames'in args
    dst=store();dst.mkdir(exist_ok=True)
    path,samples=divide(chunk,rank)
    if probe:samples=samples[:1]
    todo=[r for r in samples if not(dst/(key(r)+'.npz')).exists()]
    args[args.index('--dataset_metadata_path')+1]=str(path)
    args[args.index('--sample_num_videos')+1]=str(len(path.read_text().splitlines()))
    if todo:
        with TemporaryDirectory(dir=dst,prefix='train_bfit4k_')as d:
            dr=Path(d)
            args[args.index('--sample_dir')+1]=str(dr)
            args+=['--appearance_cache_output',str(dst),'--appearance_keys',*[r['task']+'/'+str(r['source_episode_index']) for r in todo]]
            sys.argv=['miniworld.sample',*args[3:]]
            from miniworld import sample
            sample.main()
            for r in todo:
                p=dst/(key(r)+'.npz')
                with np.load(p)as z:
                    assert int(z['episode'])==r['source_episode_index']
                    assert str(z['task'])==r['task']
                    assert z['bgr'].shape==(length(r),240,320,3)
                    assert str(z['step'])==args[args.index('--checkpoint')+1]
                with p.with_suffix('.json').open('x')as h:
                    json.dump(dict(model=args[args.index('--checkpoint')+1],roll=path.name,digest=sha(p),key=key(r)),h)
    for r in samples:
        p=dst/(key(r)+'.npz')
        assert json.loads(p.with_suffix('.json').read_text())['digest']==sha(p)
    print("B fit",chunk,rank,len(samples),"sealed")
if __name__=='__main__':
    if '--layout'in sys.argv:
        ids=[]
        for block in range(3):
            for i in range(4):
                path,data=divide(block,i)
                print(block,i,len(data),sum(length(r)for r in data))
                ids.extend(map(key,data))
        print(len(set(ids)),len(ids))
        assert len(set(ids))==len(ids)==432
    else:render(int(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)

