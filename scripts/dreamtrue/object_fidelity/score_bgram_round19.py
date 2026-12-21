"""Local DINOv2 and native all-frame PSNR for fixed Bgram round 19 pilots."""
import json,sys,os
from pathlib import Path
import torch,numpy as np
from rgb_io import D,O,rows,length,sha,key,pred
from score_object_region import enc,extract,metrics
from emit_surface import psnr
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
root=Path(os.environ['trial'])
area=Path(os.environ['localdir'])/'test'
bgram=Path(os.environ['runroot'])/'final_layers_Bgram_4000'
ids=[920040,920090,920140,920190,920240,920290]
source={r['source_episode_index']:r for r in rows('test') if r['source_episode_index'] in ids}
ref={r['episode']:r for r in json.loads((bgram/'summary.json').read_text()) if r['episode'] in ids}
assert len(source)==len(ref)==6
probe='--probe' in sys.argv
compare='--compare' in sys.argv
extra=('full19','repeat19') if compare else ()
prior={r['episode']:r for r in json.loads((root/'summary.json').read_text())['rows']} if compare else {}
assert len({a['task']for a in source.values()})==6
model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
results=[]
for ep in ([920090] if probe else ids):
    r=source[ep];prev=ref[ep];n=length(r)
    assert prev['frames']==n and prev['task']==r['task']
    b=json.loads((area/('B4000__'+key(r)+'.json')).read_text())
    reference=pred(O/'4000step/B/inference',r)
    assert sha(reference)==b['sha256']
    assert sha(bgram/(key(r)+'.mp4'))==prev['sha256']
    assert sha(D/r['video'])==prev['gt_hash']==b['gt_hash']
    assert all(b['settings'][k]==sha(Path(__file__).parent/name)for k,name in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
    p=pred(root/'round19',r)
    with np.load(area/(key(r)+'.npz'))as cache:
        assert str(cache['sha256'])==b['gt_hash']
        c=cache['crops'];v=cache['valid'];g=torch.from_numpy(cache['gt'])
    assert b['kept']==v.sum()==prev['kept']
    result=dict(task=r['task'],episode=ep,frames=n,kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),models={})
    videos=[('B',reference),('round19',p),('Bgram',bgram/(key(r)+'.mp4'))]
    for mode in extra:
        diag=json.loads((root/mode/(key(r)+'.json')).read_text())
        prior_diag=json.loads((root/(key(r)+'.json')).read_text())
        assert diag['mode']==mode and diag['source']==ep and diag['frames']==n
        assert all(diag[k]==prior_diag[k] for k in ('seed','checkpoint','round'))
        assert len(diag['values'])==len(prior_diag['values'])*(6 if mode=='repeat19' else 1)
        assert all(z[5]>0 for z in diag['values'])
        videos.append((mode,pred(root/mode/'round19',r)))
    for tag,video in videos:
        if compare and tag not in extra:
            old=prior[ep]['models'][tag]
            assert sha(video)==old['sha256'] and str(video)==old['source']
            result['models'][tag]=old
            continue
        y,h=extract(model,dict(source=str(video),frames=n,tag=tag),c,v)
        values=metrics(y,g,v)
        db=psnr(video,D/r['video'],n,r['raw_length'])
        if tag in ('B','Bgram'):
            old=prev['scores'] if tag=='Bgram' else prev['reference']
            assert max(abs(values[k]-old[k])for k in values)<1e-6
            assert abs(db-prev['psnr'if tag=='Bgram'else'b_psnr'])<1e-5
        result['models'][tag]=dict(source=str(video),sha256=h,psnr=db,**values)
    results.append(result)
    print('scores',ep,[(round(k['subject_consistency'],6),round(k['psnr'],4))for k in result['models'].values()])
if not probe:
    means={t:{k:float(np.mean([a['models'][t][k]for a in results]))for k in ('psnr','subject_consistency','adjacent','same_frame')}for t in ('B','round19','Bgram',*extra)}
    print('avg',means)
    print('deltas vs B',[(t,r['subject_consistency']/means['B']['subject_consistency']-1,r['psnr']-means['B']['psnr'])for t,r in means.items()])
    with (root/('compared.json' if compare else 'summary.json')).open('x')as f:json.dump(dict(steps=4000,settings=b['settings'],mean=means,rows=results),f,indent=2)
