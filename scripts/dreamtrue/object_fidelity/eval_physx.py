"""Evaluate MiniWorld D1/D2 on the 120 aligned B trajectories. Restore C
from uncompressed generated frames. GT evaluation data only enters scoring.
"""
import json,os,sys,hashlib,statistics
from pathlib import Path
from collections import Counter
from rgb_io import D,O,key,sha,pred,length
run=Path(os.environ['dwork'])
step,action,phase=sys.argv[1:]
conditioning=os.environ['dvariant']
d15='D1.5_Native_CrossSuppression' if float(os.environ.get('D15_NEGATIVE',0)) else 'D1.5_Native'
mode={'d4':'D4_EnactPhys','physx18':'D1_PhysX18','physx_mask':'D2_PhysXMask','physx_transport':'D3_PhysXTransport','physx_firstview':'D3_PhysXFirstView','dual_physics':(d15+'_NoCorrection' if os.getenv('D15_DISABLE_CORRECTION')=='1' else d15)}[conditioning]
assert step in ('3000','4000') and action in ('sample','restore','score','score_c','check') and phase in ('probe','full')
dest=O/(step+'step')/mode
if action!='check':dest.mkdir(exist_ok=True,parents=True)
test=D/'metadata_test.jsonl'
rows=list(map(json.loads,test.read_text().splitlines()))
assert len(rows)==len(set((r['task'],r['source_episode_index']) for r in rows))==120
assert set(Counter(r['task'] for r in rows).values())=={20}
assert not {r['pair']for r in rows}&{json.loads(x)['pair']for x in (D/'metadata_train.jsonl').read_text().splitlines()}
old=json.loads((O/'4000step/B/launch.json').read_text())
assert sha(test)==old['metadata_sha256'] and sha(D/'stat.json')==old['action_stat_sha256']
assert len({key(r)for r in rows})==120
if action=='check':
    area=Path(os.environ['localdir'])/'test'
    from miniworld.physics_condition import DIGEST
    assert sha(Path(os.environ['PHYSX_FORECAST'])/'index.json')==DIGEST
    assert all((area/(key(r)+'.npz')).exists() and (area/('B'+step+'__'+key(r)+'.json')).exists() for r in rows)
    assert json.loads((O/(step+'step')/'B/summary.json').read_text())['complete_episodes']==120
    print(step,mode,'ready',len(rows),max(map(length,rows)))
    sys.exit()
ck,=run.glob(f'epoch_*_step_{int(step):08d}.pt')
assert ck.stat().st_size>10**9
probe=phase=='probe'
if probe:
    dest=Path(os.environ['MW_PILOT_DIR']) if 'MW_PILOT_DIR' in os.environ else dest/'probe'
    dest.mkdir(exist_ok=True)
    rows=[max(rows,key=length)]
    test=dest/'single.jsonl'
    test.write_text(json.dumps(rows[0])+'\n')
folder=dest/'inference'
native=dest/'native' if probe else Path(os.environ['native_base'])/mode/step
args=old['args'].copy()+['--appearance_cache_output',str(native)]
for k,v in [('dataset_metadata_path',test),('sample_num_videos',len(rows)),('checkpoint',ck),('sample_dir',folder)]:
    args[args.index('--'+k)+1]=str(v)
cfg=dict(group=mode,condition=conditioning,forecast=sha(Path(os.environ['D15_SCENES'])) if conditioning=='dual_physics' else sha(Path(os.environ['PHYSX_FORECAST'])/'index.json'),training_run=str(run),checkpoint=str(ck),step=int(step),heldout=len(rows),args=args,seed=42,guide_rounds=[],metadata_sha256=sha(test),action_stat_sha256=sha(D/'stat.json'))
if action=='sample':
    launch=dest/'launch.json'
    if launch.exists():
        assert json.loads(launch.read_text())==cfg
    else:
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w',dir=dest)as f:
            json.dump(cfg,f,indent=2);f.flush()
            try:os.link(f.name,launch)
            except FileExistsError:assert json.loads(launch.read_text())==cfg
    pending=[r for r in rows if not pred(folder,r).is_file()]
    if pending:
        from miniworld import sample
        sys.argv=['miniworld.sample',*args[3:],'--robotwin_work_queue']
        sample.main()
    if not os.getenv('MW_PHYSX_WORKER'):assert all(pred(folder,r).is_file()for r in rows)
    sys.exit()
assert json.loads((dest/'launch.json').read_text())==cfg
import torch,numpy as np
if action=='restore':
    import eval_direct_visible as ev
    ev.seal.deterministic()
    system=ev.load()
    emit=ev.models('Bgram')
    test_only=bool(os.getenv('MW_PILOT_DIR')) and not probe
    if test_only:
        dest=Path(os.environ['MW_PILOT_DIR'])
        rows=[max(rows,key=length)]
    records=[]
    for i,row in enumerate(sorted(rows,key=length,reverse=True)):
        video_path=pred(dest/'C_restored/inference',row)
        info=video_path.with_suffix('.json')
        native_path=native/(key(row)+'.npz')
        origin=pred(folder,row)
        with np.load(native_path,allow_pickle=False) as z:
            assert str(z['step'])==str(ck)
            assert int(z['episode'])==row['source_episode_index'] and str(z['task'])==row['task']
            frames=z['bgr']
        assert frames.shape==(length(row),240,320,3)
        digest=hashlib.sha256(frames.tobytes()).hexdigest()
        if not info.exists():
            packet,trace=ev.direct(row,frames,system,test_only or probe)
            video=emit(packet,trace)
            assert video.shape==frames.shape
            t=video_path.with_suffix('.writing.mp4')
            ev.video_write(t,video)
            t.replace(video_path)
            entry=dict(task=row['task'],episode=row['source_episode_index'],frames=len(frames),
                       native_bgr_sha256=digest,raw_sha256=sha(origin),sha256=sha(video_path),
                       method='C_direct_visible_7200',code=sha(Path(ev.__file__)))
            tmp=info.with_suffix('.json.partial')
            tmp.write_text(json.dumps(entry));tmp.replace(info)
            del video,packet,trace
        entry=json.loads(info.read_text())
        assert entry['native_bgr_sha256']==digest and entry['raw_sha256']==sha(origin)
        assert entry['sha256']==sha(video_path) and entry['code']==sha(Path(ev.__file__))
        records.append(entry)
        print('C restore',i+1,key(row),len(frames))
        del frames
    (dest/'C_restored/inputs.json').write_text(json.dumps(records,indent=1))
    sys.exit()
if action=='score_c':
    dest=dest/'C_restored'
    folder=dest/'inference'
    mode+='_C'
    assert len(json.loads((dest/'inputs.json').read_text()))==len(rows)

from score_object_region import enc,extract,metrics
from emit_surface import psnr
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
area=Path(os.environ['localdir'])/'test'
net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
if os.getenv('MW_PILOT_DIR') and not probe:
    # One real longest sequence, keeping the base launch and GT path.
    rows=[max(rows,key=length)]
    probe=True
    dest=Path(os.environ['MW_PILOT_DIR'])
scores=[]
base=[]
for r in rows:
    p=pred(folder,r); n=length(r)
    b=json.loads((area/('B'+step+'__'+key(r)+'.json')).read_text())
    base.append(b['scores']['subject_consistency'])
    assert sha(D/r['video'])==b['gt_hash']
    assert all(b['settings'][k]==sha(Path(__file__).parent/name)for k,name in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
    with np.load(area/(key(r)+'.npz'))as z:
        assert str(z['sha256'])==b['gt_hash']
        c=z['crops'];v=z['valid'];g=torch.from_numpy(z['gt'])
    assert b['kept']==int(v.sum()) and len(v)==n
    y,h=extract(net,dict(source=str(p),frames=n,tag=mode),c,v)
    db=psnr(p,D/r['video'],n,r['raw_length'])
    scores.append(dict(episode=r['source_episode_index'],task=r['task'],frames=n,sha256=h,psnr=db,**metrics(y,g,v)))
    print('score',len(scores),r['task'],r['source_episode_index'],db,scores[-1]['subject_consistency'])
def avg(items):
    return {k:statistics.mean(r[k]for r in items)for k in ('subject_consistency','psnr','adjacent','same_frame')}
summary=dict(mean=avg(scores),complete_episodes=len(scores),rows=scores,by_task={k:avg([x for x in scores if x['task']==k])for k in sorted(set(q['task']for q in scores))},settings=b['settings'])
summary.update(checkpoint=str(ck),step=int(step),group=mode,mean_psnr_db=summary['mean']['psnr'])
if not probe:
    ref=json.loads((O/(step+'step')/'B/summary.json').read_text())
    assert ref['complete_episodes']==len(base)==len(scores)==120
    sc=statistics.mean(base); ps=ref['mean_psnr_db']
    mean=summary['mean']
    summary.update(baseline_B=dict(subject_consistency=sc,psnr=ps),
                   relative_gain=mean['subject_consistency']/sc-1,psnr_delta_db=mean['psnr']-ps,
                   passed=mean['subject_consistency']>=1.05*sc and mean['psnr']>=ps-.01)
tmp=dest/'summary.json.new'
tmp.write_text(json.dumps(summary,indent=2,allow_nan=False))
tmp.replace(dest/'summary.json')
if not probe:
    import csv
    with (dest/'psnr_by_episode.csv').open('w')as f:
        writer=csv.writer(f);writer.writerow(['task','episode','aligned_frames','mean_psnr_db'])
        writer.writerows([r['task'],r['episode'],r['frames'],r['psnr']]for r in scores)
    with (dest/'psnr_by_task.csv').open('w')as f:
        writer=csv.writer(f);writer.writerow(['task','mean_psnr_db'])
        writer.writerows([k,v['psnr']]for k,v in summary['by_task'].items())
print('summary',summary['mean'])
