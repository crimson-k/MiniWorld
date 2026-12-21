"""Read-only scoring of a completed export. Never imported in a forward pass."""
from score_object_region import enc,metrics,extract
from emit_surface import psnr
from rgb_io import D,O,rows,sha,key,pred,length
from pathlib import Path
import torch,numpy as np,json,sys,time,os
area=Path(os.environ['localdir'])/'test'
def audit(step,dest,probe):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    mapping=json.loads((dest/'inputs.json').read_text())
    allrows=sorted(rows('test'),key=length,reverse=True)
    if probe:allrows=allrows[:1]
    assert len(mapping)==len(allrows)==len(list(dest.glob('*.mp4')))
    scoring=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    pairs=[]
    for i,(r,output)in enumerate(zip(allrows,mapping)):
        assert output['task']==r['task'] and output['episode']==r['source_episode_index']and output['frames']==length(r)
        f=D/r['video']
        with np.load(area/(key(r)+'.npz'))as cache:
            stamp=str(cache['sha256'])
            assert stamp==sha(f)
            c=cache['crops'];v=cache['valid'];g=torch.from_numpy(cache['gt'])
        assert len(v)==length(r)
        b=json.loads((area/('B'+step+'__'+key(r)+'.json')).read_text())
        p=pred(O/(step+'step')/'B/inference',r)
        opts=b['settings']
        assert all(opts[j]==sha(Path(f))for j,f in [('evaluator','score_object_region.py'),('boxes','offline_subject_boxes.py'),('paired','score_paired_subject.py')])
        assert opts['weights_sha256']==sha_cached()
        assert sha(p)==b['sha256']and b['gt_hash']==stamp
        assert b['kept']==v.sum()and b['neighbors']==(v[1:]&v[:-1]).sum()
        y,outstamp=extract(scoring,output,c,v)
        vals=metrics(y,g,v)
        assert outstamp==output['sha256']
        outpsnr=psnr(output['source'],f,length(r),r['raw_length'])
        bpsnr=psnr(p,f,length(r),r['raw_length'])
        output.update(scores=vals,psnr=outpsnr,reference=b['scores'],b_psnr=bpsnr,kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),gt_hash=stamp)
        pairs.append(output)
        if i%20==0:print('offline',i+1,len(mapping))
    if probe:return
    with (dest/'summary.json').open('x')as stream:json.dump(pairs,stream,indent=1)
    print('evaluated',len(pairs))
from functools import lru_cache
@lru_cache(None)
def sha_cached():return sha(Path(os.environ['diroot'])/'model.safetensors')
if __name__=='__main__':audit(sys.argv[1],Path(sys.argv[2]),False)

