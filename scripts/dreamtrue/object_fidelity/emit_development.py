"""Generate the exact preselected training development clips without changing model weights, seeds or the sampler.
A uses the same sample-key filter as rendered controls. No test trajectories participate.
"""
import os,sys,json,time,inspect
from pathlib import Path as P
from rgb_io import O,X,rows,key,sha,pred,length,cv2
from material_windows import cases
home=P(os.environ['mem'])
def main():
    label,stage=sys.argv[1:3]
    assert label in ('A','keep','refresh','recall','lock','trusted','pause','topview','trustsoft','coached','advisor','anchorread')and stage in ('probe','run')
    ref='A'if label=='A'else 'C'
    a=json.loads((O/'4000step'/ref/'launch.json').read_text())['args']
    assert a[:3]==[sys.executable,'-m','miniworld.sample']
    assert a[a.index('--history_len')+1]=='1'and a[a.index('--seed')+1]=='42'
    assert not any(k in a for k in ('--asset_contours','--appearance_reference','--joint_target_root','--joint_guidance_strength'))
    assert ('--dreamtrue_frames'in a)==(ref=='C')
    a+=['--robotwin_work_queue','--appearance_train_pairs']
    dst=home/('train_'+label+'4000')
    dst.mkdir(exist_ok=True)
    dev={key(x)for x in rows('dev')}
    from miniworld import sample
    if ref=='A':
        # This existing filter originally only exposed rendered training videos.
        # Extend it to joint-command train-pairs in this process only. The normal skip path
        # handles all omitted samples and advances their RNG without sampling them.
        text=inspect.getsource(sample.main)
        old='args.appearance_train_pairs and args.robotwin_work_queue and meta.get("dreamtrue")'
        assert text.count(old)==1
        new='args.appearance_train_pairs and args.robotwin_work_queue and dataset.commands and all(r["split"]=="train" for r in dataset.episodes)'
        exec(compile(text.replace(old,new),'<development joint-command key selection>','exec'),sample.__dict__)
    elif label in ('advisor','anchorread'):
        from material_advisor import install
        install(label,dst)
    elif label=='coached':
        from coached_writer import install
        install(label,dst)
    else:
        from emitted_bank import install
        install(label,dst)
    checked=0
    for rank in range(1 if stage=='probe' else 4):
        source=X/'train_C4000'/(('r0' if not rank else 's0')+'__'+str(rank)+'_roll.jsonl')
        dataset=list(map(json.loads,source.read_text().splitlines()))
        assert all(x['split']=='train'for x in dataset)
        keep=[x for x in dataset if x['task']+'__'+str(x['source_episode_index']) in cases]
        assert all(key(x)in dev for x in keep)and len(keep)==[1,3,2,2][rank]
        def setarg(k,v):a[a.index('--'+k)+1]=str(v)
        setarg('sample_dir',dst)
        setarg('dataset_metadata_path',source)
        setarg('sample_num_videos',len(dataset))
        cmd=a+['--appearance_keys']+[x['task']+'/'+str(x['source_episode_index'])for x in keep]
        target=dst/(stage+'_rank'+str(rank)+'.json')
        if not target.is_file():target.write_text(json.dumps(dict(args=cmd,metadata=sha(source),script=sha(P(__file__))),indent=2))
        if not all(pred(dst,x).is_file() for x in keep):
            sys.argv=['miniworld.sample',*cmd[3:]]
            sample.main()
        for x in keep:
            cap=cv2.VideoCapture(str(pred(dst,x)))
            assert cap.isOpened()and abs(cap.get(cv2.CAP_PROP_FPS)-30.)<.01 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==length(x)
            cap.release()
            checked+=1
        print('checked',rank,checked,flush=True)
if __name__=='__main__':main()
