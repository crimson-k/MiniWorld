"""Plain MiniWorld validation of a matched 10-step continuation. No Bgram modules in the sampler."""
import os,sys,json
from pathlib import Path
root=Path(os.environ['trial'])
base=json.loads((Path(os.environ['out'])/'4000step/B/launch.json').read_text())
method=sys.argv[1]
assert method in ('flow','distill')
out=root/('train10'+method)
if sys.argv[2]=='sample':
    folder=Path(base['training_run']).parent/('run_20261218_bgram_train10_'+method)
    ck,=folder.glob('*_step_00004010.pt')
    ids=sys.argv[3:]
    assert len(ids)>0 and set(ids)<=set('920040 920090 920140 920190 920240 920290'.split())
    out.mkdir(exist_ok=True)
    from miniworld import sample
    args=base['args'][3:]
    args[args.index('--checkpoint')+1]=str(ck)
    args[args.index('--sample_dir')+1]=str(out)
    assert not any('guide' in a for a in args)
    args+=['--robotwin_work_queue','--episode_subset',*ids]
    print('unaltered MiniWorld',ck,ids)
    sys.argv=['miniworld.sample',*args]
    sample.main()
else:
    import torch,numpy as np
    from rgb_io import D,pred,length,key,sha,rows
    from score_object_region import enc,extract,metrics
    from emit_surface import psnr
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    area=Path(os.environ['localdir'])/'test'
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    ref=json.loads((root/'compared.json').read_text())
    full=sys.argv[2]=='score'
    tasks={(r['task'],r['source_episode_index']):r for r in rows('test')}
    scores=[]
    for a in ref['rows']:
        if not full and a['episode']!=920090:continue
        r=tasks[a['task'],a['episode']]
        n=length(r)
        b=json.loads((area/('B4000__'+key(r)+'.json')).read_text())
        assert sha(D/r['video'])==b['gt_hash'] and n==a['frames']
        assert all(b['settings'][k]==sha(Path(__file__).parent/name)for k,name in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
        with np.load(area/(key(r)+'.npz'))as cache:
            assert str(cache['sha256'])==b['gt_hash']
            c=cache['crops'];v=cache['valid'];g=torch.from_numpy(cache['gt'])
        assert a['kept']==int(v.sum())
        p=pred(out,r)
        y,h=extract(model,dict(source=str(p),frames=n,tag=method),c,v)
        db=psnr(p,D/r['video'],n,r['raw_length'])
        scores.append(dict(episode=a['episode'],task=a['task'],frames=n,sha256=h,psnr=db,**metrics(y,g,v)))
        print('scores',a['episode'],scores[-1]['subject_consistency'],db)
    if full:
        means={k:float(np.mean([z[k] for z in scores])) for k in ('psnr','subject_consistency','same_frame','adjacent')}
        print('MEAN',method,means)
        with (out/'summary.json').open('x')as f:json.dump(dict(mean=means,rows=scores),f,indent=2)
