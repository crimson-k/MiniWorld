"""Full-frame DINOv2 diagnostic. Ground truth is read only in this offline scorer."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib,json,os,statistics,time
import cv2,numpy as np,torch
from torch.nn import functional as F
import score_memento as encoder
from score_memento import sha,atomic

SETTINGS={**encoder.SETTINGS,'name':'MiniWorld paired subject consistency',
          'reference':'aligned ground truth RGB at the same frame index, including frame 0',
          'reduction':'0.5 * (mean cos(pred[t],pred[t-1]), t>=1) + 0.5 * (mean cos(pred[t],GT[t]), t>=0); mean per video',
          'encoder_source':sha(Path(encoder.__file__))}
SETTINGS.pop('exclude_self')
FIELDS=[k+s for s in ('','_stride4')for k in ('subject_consistency','adjacent','same_frame')]
def metrics(pred,gt):
    assert pred.shape==gt.shape and len(pred)>=5 and pred.ndim==2
    pred,gt=(F.normalize(x.double(),dim=-1) for x in (pred,gt))
    out={}
    for every,suffix in [(1,''),(4,'_stride4')]:
        v,r=pred[::every],gt[::every]
        a=F.cosine_similarity(v[1:],v[:-1]).mean().item()
        b=F.cosine_similarity(v,r).mean().item()
        out.update({'adjacent'+suffix:a,'same_frame'+suffix:b,'subject_consistency'+suffix:(a+b)*.5})
    return out
def check():
    e=torch.eye(9)
    a=metrics(e,e)
    assert a['subject_consistency']==a['subject_consistency_stride4']==.5 and a['same_frame']==1
    assert metrics(e,e.roll(1,0))['same_frame']==0
    assert metrics(e[:1].expand_as(e),e)['same_frame']==1/9
    assert metrics(e[:1].expand_as(e),e)['same_frame_stride4']==1/3
    assert metrics(e.repeat_interleave(2,0),e.repeat_interleave(2,0))['adjacent']==9/17
def group(rows):
    bucket=defaultdict(list)
    for x in rows:bucket[x['tag']].append(x)
    return {k:dict(n=len(v),**{f:statistics.fmean(x[f]for x in v) for f in FIELDS})for k,v in sorted(bucket.items())}
def identity(row):return row['task'],int(row['episode'])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--cache',type=Path,default=Path(os.environ['out'])/'paired_subject'/'features')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    p.add_argument('--probe',action='store_true')
    args=p.parse_args()
    check()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    allrows=json.loads(args.manifest.read_text())
    assert len(allrows)==len({(x['tag'],identity(x))for x in allrows})>0
    assert 0<=args.shard<args.shards
    refs=[r for r in (json.loads(args.reference.read_text()) if args.reference else allrows)if r['tag']=='GT']
    reference={identity(r):r for r in refs}
    assert len(reference)==len(refs)>0
    for r in allrows:
        base=reference[identity(r)]
        assert r['frames']==base['frames'] and r['frames']>=5
        if r['tag']!='GT':assert r['source']!=base['source']
    rows=allrows[args.shard::args.shards]
    if args.probe:rows=[max((r for r in rows if r['tag']!='GT'),key=lambda r:r['frames'])]
    key=hashlib.sha256(json.dumps(SETTINGS,sort_keys=True).encode()).hexdigest()[:16]
    root=args.cache/key
    root.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    model=None
    def tokens(r):
        nonlocal model
        digest=sha(r['source'])
        assert digest==r.get('sha256',digest)
        path=root/(digest+'_'+str(r['frames'])+'.npz')
        if path.exists() and not args.probe:
            with np.load(path,allow_pickle=False) as stored:
                f=torch.from_numpy(stored['features'])
                available=int(stored['available'])
        else:
            if model is None:
                model=encoder.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
            chk,available,rgb=encoder.decode(r)
            assert chk==digest
            f=encoder.extract(model,rgb,args.batch)
            temp=path.with_suffix('.'+str(os.getpid())+'.npz')
            np.savez(temp,features=f.numpy(),available=available)
            temp.replace(path)
        assert f.shape==(r['frames'],768) and torch.isfinite(f).all() and (f.norm(dim=1)>0).all()
        assert available==r['frames'] or (r['tag']=='GT' and 0<=available-r['frames']<=3)
        return f,digest,available
    results=[]
    for i,r in enumerate(rows):
        gt,gsha,_=tokens(reference[identity(r)])
        f,h,n= tokens(r)
        if r['tag']!='GT':assert h!=gsha
        sc=metrics(f,gt)
        if args.probe:
            v,g=(x.numpy().astype('float64')for x in (f,gt))
            def cos(x,y):return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
            for stride,ext in [(1,''),(4,'_stride4')]:
                u=v[::stride]
                a=np.mean([cos(x,y)for x,y in zip(u,u[1:])])
                b=np.mean([cos(x,y)for x,y in zip(u,g[::stride])])
                assert abs(sc['same_frame'+ext]-b)<1.e-10 and abs(sc['adjacent'+ext]-a)<1.e-10
                assert abs(sc['subject_consistency'+ext]-(a+b)/2)<1.e-10
        results.append(dict(r,**sc,actual_frames=n,sha256=h,gt_sha256=gsha))
        if i%10==0 or i+1==len(rows):print('scored',i+1,'/',len(rows),r['tag'],identity(r),round(time.monotonic()-start,1),'sec','peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    data=dict(configuration=SETTINGS,manifest_sha256=sha(args.manifest),code_sha256=sha(Path(__file__)),summary=group(results),rows=results)
    atomic(args.output,data)
    for k,d in data['summary'].items():print(k,d['n'],*(round(d[f],8)for f in FIELDS))
if __name__=='__main__':main()

