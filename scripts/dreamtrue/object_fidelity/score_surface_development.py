"""Publish causal C plus memory videos and then score the closed files on the selected development set."""
import os,sys,json,math,hashlib,time
from pathlib import Path
import numpy as np,torch
from evaluation.final_video import strict_rgb_frames
from causal_transport import root
from common import X,D,pred,S,read_rows,key,nframes,bgr,fk,video_write,O
from score_object_region import extract,metrics,enc
from rgb_io import robot
area=Path(os.environ['localdir'])
def psnr(p,q,n,count):
    a=strict_rgb_frames(p,n,30,(320,240))
    b=strict_rgb_frames(q,count,30,(320,240))
    val=[]
    for x,y in zip(a,b):
        mse=np.square(x.astype('f')-y.astype('f')).mean(dtype=np.float64)
        val.append(10*math.log10(65025/mse))
    assert len(val)==n
    return np.mean(val).item()

from offline_subject_boxes import frame_boxes
import score_paired_subject as paired
def reference_rows(rows,folder):
    dirs={'B':O/'causal_memory_20261216/train_render4000','C':X/'train_C4000','M':O/'causal_memory_20261216/dev_ink4000/atlas_focusink'}
    eight={(x['task'],x['episode'],x['tag']):x for x in json.loads((area/'development_inputs.json').read_text())}
    index=[]
    for r in rows:
        ids=(r['task'],r['source_episode_index'])
        gt=D/r['video']
        meta=(dict(task=ids[0],episode=ids[1],frames=nframes(r)))
        manifest={t:dict(**meta,tag=t,source=str(p),sha256=enc.sha(p),actual_frames=(r['raw_length']if t=='GT' else nframes(r)))for t,p in [('GT',gt)]+[(t,pred(d,r))for t,d in dirs.items()]}
        if ids+('GT',) in eight:
            assert all(x['sha256']==eight[(*ids,t)]['sha256']for t,x in manifest.items())
        index.append(manifest)
    return index
def run(probe):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    judge=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    dst=area/'development48'
    dst.mkdir(exist_ok=True)
    pool=sorted(read_rows('dev'),key=nframes,reverse=True)
    assert len(pool)==48 and not set(r['pair']for r in pool).intersection(r['pair']for r in read_rows('fit')+read_rows('test'))
    cases=pool[:1]if probe else pool
    rows=reference_rows(cases,dst)
    dest=dst/('probe_manifest.json'if probe else 'manifest.json')
    if dest.exists():assert json.loads(dest.read_text())==rows
    else:enc.atomic(dest,rows)
    for i,(r,group)in enumerate(zip(cases,rows)):
        out=dst/(key(r)+'.json')
        if out.exists():
            old=json.loads(out.read_text())
            assert all(old[k]['sha256']==group[k]['sha256']for k in group)
            continue
        gt=group['GT']
        cache=dst/(key(r)+'.npz')
        prev=area/'dev'/cache.name
        if prev.exists() and not cache.exists():
            cache.symlink_to(prev)
        if cache.exists():
            with np.load(cache)as tmp:
                assert str(tmp['sha256'])==gt['sha256']
                c,v,t=tmp['crops'],tmp['valid'],torch.from_numpy(tmp['gt'])
        else:
            c,v=frame_boxes(r)
            t,h=extract(judge,gt,c,v)
            with cache.open('xb')as f:np.savez(f,gt=t.numpy(),sha256=h,crops=c,valid=v)
        for tag,item in group.items():
            fpath=area/'dev'/(tag+'__'+key(r)+'.json')
            if fpath.exists():
                old=json.loads(fpath.read_text())
                assert old['sha256']==item['sha256'] and old['gt_hash']==gt['sha256']
                vals=old['scores']
            else:
                y=t if tag=='GT'else extract(judge,item,c,v)[0]
                vals=metrics(y,t,v)
            db=None if tag=='GT'else psnr(item['source'],gt['source'],nframes(r),gt['actual_frames'])
            item.update(scores=vals,psnr=db,kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),gt_hash=gt['sha256'])
        enc.atomic(out,group)
        print(i+1,key(r),[round(a['scores']['subject_consistency'],5)for a in group.values()],round(time.monotonic()-start,2))
    if not probe:
        reports=[json.loads((dst/(key(r)+'.json')).read_text())for r in pool]
        for k in reports[0]:
            print(k,'48 mean',np.mean([a[k]['scores']['subject_consistency']for a in reports]),np.mean([a[k]['psnr']or 0 for a in reports]))
    print('complete',len(rows),round(time.monotonic()-start,2))
if __name__=='__main__':run('--probe'in sys.argv)

