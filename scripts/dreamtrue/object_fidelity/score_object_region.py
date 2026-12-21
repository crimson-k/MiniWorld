"""Offline, ground-truth anchored local paired subject diagnostic for locked MiniWorld videos."""
import argparse, os, time, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import score_memento as enc
import score_paired_subject as paired
from common import O,D,read_rows,nframes,key
from offline_subject_boxes import frame_boxes
from collections import defaultdict

def metrics(x,g,valid):
    if valid.all():return paired.metrics(x,g)
    out={}
    xv,gv=[F.normalize(t.double(),dim=1)for t in (x,g)]
    for s,ext in ((1,''),(4,'_stride4')):
        idx=torch.as_tensor(np.flatnonzero(valid&(np.arange(len(valid))%s==0)))
        # A gap in the GT visibility must not become a new adjacent-frame pair.
        nexts=idx[1:][torch.diff(idx)==s]
        assert len(nexts)>0
        a=(xv[nexts]*xv[nexts-s]).sum(1).mean().item()
        b=(xv[idx]*gv[idx]).sum(1).mean().item()
        out.update({'subject_consistency'+ext:.5*(a+b),'same_frame'+ext:b,'adjacent'+ext:a})
    return out

@torch.inference_mode()
def extract(model,row,crops,valid):
    digest,_,rgb=enc.decode(row)
    x=torch.from_numpy(rgb).cuda()
    out=torch.empty((len(x),3,210,280),device='cuda')
    # Batch equal-size rectangles for exactly the same antialiased bicubic resize as the global score.
    for width in np.unique(crops[valid,2]):
        rows=np.flatnonzero(valid&(crops[:,2]==width))
        height=int(width)*3//4
        ids,u,v=[torch.as_tensor(a,device='cuda',dtype=torch.long)for a in (rows,crops[rows,0],crops[rows,1])]
        a=v[:,None,None]+torch.arange(height,device='cuda')[None,:,None]
        b=u[:,None,None]+torch.arange(int(width),device='cuda')[None,None,:]
        patch=x[ids[:,None,None],a,b].permute(0,3,1,2).float()
        out[ids]=F.interpolate(patch,(210,280),mode='bicubic',antialias=True,align_corners=False)
    ids=torch.as_tensor(np.flatnonzero(valid),device='cuda')
    mean=out.new_tensor([.485,.456,.406])[None,:,None,None]
    std=out.new_tensor([.229,.224,.225])[None,:,None,None]
    f=torch.zeros(len(rgb),768)
    for j in ids.split(64):
        pp=(out[j].round().clamp_(0,255).div_(255.)-mean)/std
        f[j.cpu()]=model(pp).cpu()
    assert torch.isfinite(f).all()and ((f.norm(dim=1)>0).numpy()==valid).all()
    return f,digest

def rows_for(split):
    folder=O/'paired_subject'
    if split=='dev':return json.loads((Path(os.environ['localdir'])/'development_inputs.json').read_text())
    if split=='test':
        tags=['GT','B4000','C4000','M4000','A4000','M04000','MF4000','MR4000','ML4000','BR4000','CR4000','BR04000','CR04000']
        items=[]
        for label in ['base','gen','appearance4000','restorer4000','zero4000']:
            data=json.loads((folder/(label+'_inputs.json')).read_text())
            items.extend(r for r in data if r['tag']in tags)
        return sorted(items,key=lambda x:tags.index(x['tag']))
    raise ValueError(split)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['dev','test'])
    ap.add_argument('rank',type=int)
    ap.add_argument('world',type=int)
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--cases',type=int)
    ap.add_argument('--labels',nargs='+')
    a=ap.parse_args()
    started=time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    config={**paired.SETTINGS,'crop':'GT full bounding box, factor 1.20, 4:3, rescale to 280x210. Each full-frame pose plus silhouette offset and extent interpolated from 4-frame annotations.',
        'keep':'object_pixels >= 128, both endpoints required for each temporal pair',
        'evaluator':enc.sha(Path(__file__)),'boxes':enc.sha(Path('offline_subject_boxes.py')),'paired':enc.sha(Path('score_paired_subject.py'))}
    home=Path(os.environ['localdir'])/a.split
    home.mkdir(parents=True,exist_ok=True)
    ids=lambda r:(r['task'],int(r['episode']))
    samples=defaultdict(dict)
    for r in rows_for(a.split):
        assert 'tag' in r and 'sha256'in r
        assert r['tag']not in samples[ids(r)]
        samples[ids(r)][r['tag']]=r
    assert len(samples)==(8 if a.split=='dev'else 120)
    matched=[r for r in read_rows(a.split)if (r['task'],r['source_episode_index'])in samples]
    assert len(matched)==len(samples)
    ranked=sorted(matched,key=nframes,reverse=True)
    if a.cases:ranked=ranked[:a.cases]
    subset=ranked[a.rank::a.world]
    labels=a.labels or list(next(iter(samples.values())).keys())
    assert 'GT'in labels and all(set(labels)<=set(s)for s in samples.values())
    if a.probe:subset=subset[:1];labels=['GT', 'B' if a.split=='dev'else 'B4000']
    todo=[]
    for r in subset:
        uid=(r['task'],r['source_episode_index'])
        group=samples[uid]
        assert Path(group['GT']['source']).resolve()==(D/r['video']).resolve()
        assert all(group[t]['frames']==nframes(r)for t in labels)
        todo.append((r,group))
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    for r,unit in todo:
        c,v=frame_boxes(r)
        stem=key(r)
        src=unit['GT']
        gt_path=home/(stem+'.npz')
        if gt_path.exists():
            with np.load(gt_path)as f:
                assert np.array_equal(c,f['crops']) and np.array_equal(v,f['valid'])
                assert str(f['sha256'])==src['sha256']==enc.sha(src['source'])
                gt=torch.from_numpy(f['gt'])
        else:
            gt,h=extract(model,src,c,v)
            with gt_path.open('xb')as file:
                np.savez(file,gt=gt.numpy(),sha256=h,crops=c,valid=v)
        for name in labels:
            row=unit[name]
            result=home/(name+'__'+stem+'.json')
            if result.exists():
                z=json.loads(result.read_text())
                assert z['sha256']==row['sha256']and z['gt_hash']==src['sha256'] and z['settings']==config
                continue
            y,h=(gt,src['sha256'])if name=='GT'else extract(model,row,c,v)
            vals=metrics(y,gt,v)
            if a.probe:
                yt,gt2=(F.normalize(t.double(),dim=-1).numpy() for t in (y,gt))
                for s,ext in [(1,''),(4,'_stride4')]:
                    keep=np.arange(0,len(v),s);keep=keep[v[keep]]
                    it=keep[1:][np.diff(keep)==s]
                    u=np.mean([np.dot(yt[i],gt2[i])for i in keep])
                    t=np.mean([np.dot(yt[i],yt[i-s])for i in it])
                    assert abs(vals['subject_consistency'+ext]-(u+t)/2)<1e-10
            enc.atomic(result,dict(tag=name,task=row['task'],episode=row['episode'],sha256=h,gt_hash=src['sha256'],
                scores=vals,frames=len(v),kept=int(v.sum()),neighbors=int((v[1:]&v[:-1]).sum()),settings=config))
            print(name,stem,round(vals['subject_consistency'],7),int(v.sum()),round(time.monotonic()-started,1),flush=True)
    print('complete',len(todo),round(time.monotonic()-started,1),torch.cuda.max_memory_reserved()//1048576,flush=True)
if __name__=='__main__':main()
