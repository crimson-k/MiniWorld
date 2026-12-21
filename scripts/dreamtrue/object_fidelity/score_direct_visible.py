"""Offline matched comparison against C and its SHA-matched B input, fixed six perturbations."""
import os,sys,json,time
from pathlib import Path
from rgb_io import rows,sha,key,length,D,O,pred
import torch,numpy as np
from eval_direct_visible import memory
from score_link_checkpoints import area,enc,extract,metrics,psnr,sha_cached
def score(step):
    root=Path(os.environ['runroot'])
    folder=Path(os.environ['direct'])/step
    old={a['episode']:a for a in json.loads((root/('final_layers_Bgram_'+step)/'summary.json').read_text())}
    paired='--paired'in sys.argv
    if paired:old={a['task']:a for a in json.loads((root/('final_layers_Bgram_'+step)/'summary.json').read_text()) if a['episode']==40}
    pool=[r for r in rows('test') if r['source_episode_index']==40]if paired else [r for r in rows('test') if r['source_episode_index'] in (920040,920090,920140,920190,920240,920290)]
    assert len(pool)==len(set(r['task']for r in pool))==6
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    out=[]
    for r in pool:
        ep=r['source_episode_index'];n=length(r)
        row=json.loads((folder/(key(r)+'.json')).read_text())
        c=old[r['task']if paired else ep]
        b=json.loads((area/('B'+step+'__'+key(r)+'.json')).read_text())
        assert sha(Path(c['source']))==c['sha256'] and row['raw_sha256']==c['raw_sha256']
        assert sha(pred(O/(step+'step')/'B/inference',r))==b['sha256']
        assert all(b['settings'][k]==sha(Path(fn))for k,fn in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
        assert b['settings']['weights_sha256']==sha_cached()
        with np.load(area/(key(r)+'.npz'))as cache:
            assert str(cache['sha256'])==sha(D/r['video'])==b['gt_hash']==c['gt_hash']
            crop=cache['crops'];v=cache['valid'];g=torch.from_numpy(cache['gt'])
        assert c['frames']==len(v)==n and c['kept']==v.sum()
        y,h=extract(model,row,crop,v)
        assert h==row['sha256']
        row.update(scores=metrics(y,g,v),psnr=psnr(row['source'],D/r['video'],n,r['raw_length']),C=c['scores'],C_psnr=c['psnr'],B=c['reference'],B_psnr=c['b_psnr'])
        out.append(row)
        print(ep, row['scores']['subject_consistency'],row['psnr'])
    with (folder/('summary_paired.json'if paired else 'summary_six.json')).open('x')as f:json.dump(out,f,indent=2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
torch.set_num_threads(1)
with memory():score(sys.argv[1])

