"""Companion to score_object_region: report all methods available on the six preselected inspection clips."""
import sys,os,hashlib,json,time
import torch
import numpy as np
from pathlib import Path
import score_object_region as roi
from score_object_region import paired, enc, O, D, frame_boxes, read_rows, key, nframes, extract, metrics
def main():
    split,rank,total=sys.argv[1:4]
    probe='--probe' in sys.argv
    assert split=='fixed'
    folder=O/'paired_subject'
    inrows=lambda s:json.loads((folder/(s+'_inputs.json')).read_text())
    fixed=inrows('local4000')
    control=inrows('edge_control')
    samples={paired.identity(row):{}for row in fixed}
    assert len(samples)==6 and {paired.identity(r)for r in control}==set(samples)
    for r in roi.rows_for('test')+fixed+control:
        step=paired.identity(r)
        if step in samples:
            assert r['tag']not in samples[step]
            samples[step][r['tag']]=r
    assert all(len(v)==16 for v in samples.values())
    cases=sorted((r for r in read_rows('test')if (r['task'],r['source_episode_index'])in samples),key=nframes,reverse=True)
    assert len(cases)==len({r['task']for r in cases})==6
    partition=cases[int(rank)::int(total)]
    if probe:partition=partition[:1]
    path=Path(os.environ['localdir'])/'fixed'
    path.mkdir(exist_ok=True,parents=True)
    config={**paired.SETTINGS,'crop':'GT full bounding box, factor 1.20, 4:3, rescale to 280x210. Each full-frame pose plus silhouette offset and extent interpolated from 4-frame annotations.',
            'keep':'object_pixels >= 128, both endpoints required for each temporal pair',
            'evaluator':enc.sha(Path(roi.__file__)),'boxes':enc.sha(Path('offline_subject_boxes.py')),'paired':enc.sha(Path('score_paired_subject.py')),
            'selection':enc.sha(Path(__file__))}
    stamp=hashlib.sha256(json.dumps(paired.SETTINGS,sort_keys=True).encode()).hexdigest()[:16]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    t=time.monotonic()
    model=enc.network(os.environ['dino_code'],Path(os.environ['diroot'])/'model.safetensors')
    for r in partition:
        c,v=frame_boxes(r)
        uid=key(r)
        row=samples[r['task'],r['source_episode_index']]
        assert Path(row['GT']['source']).resolve()==(D/r['video']).resolve()
        gt=None;whole_gt=None
        for label in ['GT','B4000']if probe else row:
            item=row[label]
            assert item['frames']==len(c)==len(v)==nframes(r)
            file=path/(label+'__'+uid+'.json')
            if file.exists():
                prev=json.loads(file.read_text())
                assert prev['sha256']==item['sha256'] and prev['settings']==config
                if label!='GT':continue
                with np.load(path/(uid+'.npz'))as a:
                    gt=torch.from_numpy(a['f'])
                    whole_gt=torch.from_numpy(a['whole'])
                    assert np.array_equal(v,a['v']) and np.array_equal(c,a['c'])
                continue
            f,h=extract(model,item,c,v)
            cached=folder/'features'/stamp/(h+'_'+str(len(c))+'.npz')
            if cached.exists():
                with np.load(cached)as z:full=torch.from_numpy(z['features'])
            else:full=enc.extract(model,enc.decode(item)[2],64)
            if label=='GT':
                gt,whole_gt=f,full
                with (path/(uid+'.npz')).open('xb')as s:np.savez(s,f=f.numpy(),whole=full.numpy(),v=v,c=c)
            scores=metrics(f,gt,v)
            if v.all():
                same=paired.metrics(f,gt)
                assert same==scores
            enc.atomic(file,dict(tag=label,task=r['task'],episode=r['source_episode_index'],sha256=h,gt_hash=row['GT']['sha256'],
                scores=scores,whole=metrics(full,whole_gt,v),frames=len(v),kept=int(v.sum()),
                neighbors=int((v[:-1]&v[1:]).sum()),settings=config))
            print(label,uid,int(v.sum()),round(scores['subject_consistency'],6),round(time.monotonic()-t,1),flush=True)
    print('complete',len(partition),'peak',torch.cuda.max_memory_reserved()//1048576,flush=True)
if __name__=='__main__':main()
