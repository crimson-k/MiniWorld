"""Locked local and full-frame scores for the train-development renders only. No feedback into generation."""
import os,sys,json,time
from pathlib import Path
import numpy as np,torch
from emit_surface import psnr
from score_object_region import extract,metrics,enc
from rgb_io import rows as read_rows,key,length as nframes,O,X,pred
area=Path(os.environ['localdir'])
root=Path(os.environ['runroot'])
def run(variant,probe):
    wd=root/variant
    pool=read_rows('dev')
    assert len(pool)==48
    table={}
    for r in pool:
        sample=json.loads((area/'development48'/(key(r)+'.json')).read_text())
        for name,row in sample.items():
            if name in ('GT','B','C','M'):table[(r['task'],r['source_episode_index'],name)]=row

    sample=sorted(pool,key=nframes,reverse=True)
    if probe:sample=sample[:1]
    start=time.monotonic();pending=[]
    def row(r,tag):return table[(r['task'],r['source_episode_index'],tag)]
    for r in sample:
        path=wd/(key(r)+'.mp4')
        pending.append((r,path,enc.sha(path)))
    if not probe:assert len(list(wd.glob('*.mp4')))==48
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    judge=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    res=[]
    for r,p,h in pending:
        gt=row(r,'GT')
        assert enc.sha(gt['source'])==gt['sha256']
        with np.load(area/'development48'/(key(r)+'.npz'))as f:
            assert str(f['sha256'])==gt['sha256']
            c,v,t=f['crops'],f['valid'],torch.from_numpy(f['gt'])
        n=nframes(r)
        item=dict(source=str(p),tag=variant,task=r['task'],episode=r['source_episode_index'],sha256=h,frames=n)
        y,_=extract(judge,item,c,v)
        vals=metrics(y,t,v)
        db=psnr(p,gt['source'],n,gt['actual_frames'])
        item.update(scores=vals,psnr=db,kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),gt_hash=gt['sha256'])
        print(p.name,round(vals['subject_consistency'],6),round(db,5),flush=True)
        res.append(item)
    print('finished',len(res),np.mean([r['scores']['subject_consistency']for r in res]),np.mean([r['psnr']for r in res]),round(time.monotonic()-start,3),torch.cuda.max_memory_reserved()//1048576,flush=True)
    if probe:return
    with (wd/'summary.json').open('x')as f:json.dump(res,f,indent=2)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

