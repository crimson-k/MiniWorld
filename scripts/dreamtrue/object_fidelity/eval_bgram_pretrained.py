"""Evaluate the same Bgram-teacher checkpoint twice, with and without repeated inference feedback."""
import json,os,sys,hashlib,statistics
from pathlib import Path
from collections import Counter
from rgb_io import D,O,key,sha,pred,length
run=Path(os.environ['run'])
step,mode,action,phase=sys.argv[1:]
assert mode in ('plain','r19') and step in ('3000','4000') and action in ('sample','score','check') and phase in ('probe','full')
dest=O/(step+'step')/('BgramTrain_'+mode)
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
    dest=dest/'probe'
    dest.mkdir(exist_ok=True)
    rows=[max(rows,key=length)]
    test=dest/'single.jsonl'
    test.write_text(json.dumps(rows[0])+'\n')
folder=dest/'inference'
args=old['args'].copy()
for k,v in [('dataset_metadata_path',test),('sample_num_videos',len(rows)),('checkpoint',ck),('sample_dir',folder)]:
    args[args.index('--'+k)+1]=str(v)
cfg=dict(group='BgramTrain_'+mode,training_run=str(run),checkpoint=str(ck),step=int(step),heldout=len(rows),args=args,seed=42,guide_rounds=list(range(19,25))if mode=='r19' else [],metadata_sha256=sha(test),action_stat_sha256=sha(D/'stat.json'))
if action=='sample':
    (dest/'launch.json').write_text(json.dumps(cfg,indent=2))
    pending=[r for r in rows if not pred(folder,r).is_file()]
    if pending:
        if mode=='plain':
            from miniworld import sample
            sys.argv=['miniworld.sample',*args[3:],'--robotwin_work_queue']
            sample.main()
        else:
            os.environ['trial']=str(dest)
            os.environ['BGRAM_FEEDBACK']='repeat19'
            from guide_bgram_round19 import run as feedback
            feedback(cfg,pending,folder)
    assert all(pred(folder,r).is_file()for r in rows)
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
scores=[]
for r in rows:
    p=pred(folder,r); n=length(r)
    b=json.loads((area/('B4000__'+key(r)+'.json')).read_text())
    assert sha(D/r['video'])==b['gt_hash']
    assert all(b['settings'][k]==sha(Path(__file__).parent/name)for k,name in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
    with np.load(area/(key(r)+'.npz'))as z:
        assert str(z['sha256'])==b['gt_hash']
        c=z['crops'];v=z['valid'];g=torch.from_numpy(z['gt'])
    assert b['kept']==int(v.sum()) and len(v)==n
    if mode=='r19':
        rr=json.loads((dest/'repeat19'/(key(r)+'.json')).read_text())
        assert rr['frames']==n and rr['source']==r['source_episode_index'] and len(rr['values'])==6*((1+(n-1)//4+1)//2)
    y,h=extract(net,dict(source=str(p),frames=n,tag=mode),c,v)
    db=psnr(p,D/r['video'],n,r['raw_length'])
    scores.append(dict(episode=r['source_episode_index'],task=r['task'],frames=n,sha256=h,psnr=db,**metrics(y,g,v)))
    print('score',len(scores),r['task'],r['source_episode_index'],db,scores[-1]['subject_consistency'])
def avg(items):
    return {k:statistics.mean(r[k]for r in items)for k in ('subject_consistency','psnr','adjacent','same_frame')}
summary=dict(mean=avg(scores),complete_episodes=len(scores),rows=scores,by_task={k:avg([x for x in scores if x['task']==k])for k in sorted(set(q['task']for q in scores))},settings=b['settings'])
with (dest/'summary.json').open('w')as f:json.dump(summary,f,indent=2)
print('summary',summary['mean'])
