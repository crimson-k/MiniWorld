"""PointWorld motion forecast at block 18, fixed 120-video benchmark. GT object masks are opened only by score."""
import json,os,sys,hashlib,statistics
from pathlib import Path
from collections import Counter
from rgb_io import D,O,key,sha,pred,length
run=Path(os.environ['run'])
step,action,phase=sys.argv[1:]
conditioning=os.getenv('PW_CONTROL','paired')
assert conditioning in ('paired','off','fk')
mode={'paired':'PointWorld18','off':'PointWorld18_off','fk':'PointWorld18_fk'}[conditioning]
assert step in ('3000','4000') and action in ('sample','score','check') and phase in ('probe','full')
dest=O/(step+'step')/mode
dest.mkdir(exist_ok=True,parents=True)
test=D/'metadata_test.jsonl'
rows=list(map(json.loads,test.read_text().splitlines()))
assert len(rows)==len(set((r['task'],r['source_episode_index']) for r in rows))==120
assert set(Counter(r['task'] for r in rows).values())=={20}
assert not {r['pair']for r in rows}&{json.loads(x)['pair']for x in (D/'metadata_train.jsonl').read_text().splitlines()}
old=json.loads((O/'4000step/B/launch.json').read_text())
assert sha(test)==old['metadata_sha256'] and sha(D/'stat.json')==old['action_stat_sha256']
assert len({key(r)for r in rows})==120
if action=='check':
    assert all((Path(os.environ['localdir'])/'test'/(key(r)+'.npz')).exists() for r in rows)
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
args=old['args'].copy()+['--pointworld_forecast',str(Path(os.environ['pwdata'])/'trajectories'),'--pointworld_mode',conditioning]
for k,v in [('dataset_metadata_path',test),('sample_num_videos',len(rows)),('checkpoint',ck),('sample_dir',folder)]:
    args[args.index('--'+k)+1]=str(v)
cfg=dict(group=mode,condition=conditioning,projection_block=18,forecast=sha(Path(os.environ['pwdata'])/'trajectories/index.json'),training_run=str(run),checkpoint=str(ck),step=int(step),heldout=len(rows),args=args,seed=42,guide_rounds=[],metadata_sha256=sha(test),action_stat_sha256=sha(D/'stat.json'))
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
    if not os.getenv('MW_PW_WORKER'):assert all(pred(folder,r).is_file()for r in rows)
    sys.exit()
import torch,numpy as np
from score_object_region import enc,extract,metrics
from emit_surface import psnr
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
assert json.loads((dest/'launch.json').read_text())==cfg
area=Path(os.environ['localdir'])/'test'
net=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
if action=='score' and os.getenv('MW_PILOT_DIR') and not probe:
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
