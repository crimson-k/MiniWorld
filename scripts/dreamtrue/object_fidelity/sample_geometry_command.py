"""Same MiniWorld launch and development trajectories with projected motor response.
All inputs are generated deterministically from the first image and the official commands.
"""
from pathlib import Path
import os,sys,json
from rgb_io import rows,key,pred,X,O,sha,FK,D,length
home=Path(os.environ['runroot'])
area=Path(os.environ['localdir'])

def main():
    kind,rank=sys.argv[1:3]
    assert kind in ('B','C')and rank in '0123'
    probe='--probe'in sys.argv;step='4000'
    root=home/('train_armcmd_'+kind+'4000')
    raw=root/'raw'
    raw.mkdir(exist_ok=True,parents=True)
    args=json.loads((O/(step+'step')/kind/'launch.json').read_text())['args']
    assert args[:3]==[sys.executable,'-m','miniworld.sample']
    assert args[args.index('--history_len')+1]=='1'and args[args.index('--seed')+1]=='42'
    assert not any(k in args for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    source=X/'train_C4000'/(('r0' if rank=='0'else 's0')+'__'+rank+'_roll.jsonl')
    src=list(map(json.loads,source.read_text().splitlines()))
    known={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    work=[r for r in src if(r['task'],r['source_episode_index'])in known]
    assert len(work)==[1,3,2,2][int(rank)] and all(z['split']=='train'for z in src)
    assert set(map(key,work)).issubset(set(map(key,rows('dev'))))
    # The original evaluation reads index zero to establish the latent and RNG shapes.
    # This unselected row is never rolled out. Its command render remains unchanged.
    folder=root/('input'+rank);folder.mkdir(exist_ok=True)
    base=home/'arm_motion_cmd'
    spec=json.loads((base/'commands.json').read_text())
    signature=dict(stats=spec['stats'],actions={},variant=spec['variant'],priming_only=key(src[0]))
    for i,r in enumerate([src[0]]+work):
        file=key(r)+'.npy'
        f=(base if i else FK)/file
        assert f.is_file()
        signature['actions'][file]=sha(D/r['action'])
        if i:assert spec['actions'][file]==signature['actions'][file]
        if not (folder/file).exists():(folder/file).symlink_to(f)
        assert (folder/file).resolve()==f.resolve()
    (folder/'commands.json').write_text(json.dumps(signature))
    if probe:work=[max(work,key=length)]
    else:work=[r for r in work if not (raw/(key(r)+'.npz')).exists()]
    if not work:
        print('all present');return
    def fix(k,v):args[args.index('--'+k)+1]=str(v)
    fix('sample_dir',root)
    fix('dataset_metadata_path',source)
    fix('sample_num_videos',len(src))
    fix('dreamtrue_frames',folder)
    args+=['--robotwin_work_queue','--appearance_cache_output',str(raw),'--appearance_train_pairs','--appearance_keys']
    args.extend([r['task']+'/'+str(r['source_episode_index'])for r in work])
    (root/('launch_'+rank+('_probe'if probe else '')+'.json')).write_text(json.dumps(dict(kind=kind,args=args,seed=42,rank=rank,probe=probe,keys=list(map(key,work))),indent=2))
    sys.argv=['miniworld.sample',*args[3:]]
    from miniworld import sample
    sample.main()
    for r in work:
        assert (raw/(key(r)+'.npz')).is_file()
        assert pred(root,r).is_file()
    print('complete',len(work),rank,flush=True)
if __name__=='__main__':main()

