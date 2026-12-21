"""Compare the same camera frames with the installed WorldArena subject_consistency metric."""
import hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path

root=Path(os.environ['ex'])/'six_views4000'/'object_consistency'
wa=Path(os.environ['WA'])
source=json.loads((root/'manifest.json').read_text())
metric='subject_consistency'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
out=root/metric
out.mkdir(exist_ok=True)
def sample(r): return Path(r['file']).stem
def score(runner_rows):
    import cv2
    import torch
    from video_quality.manifest import prepare,atomic_write_json
    from video_quality.runner import run_evaluate
    from video_quality.WorldArena.dynamic_degree import DynamicDegree
    cv2.setNumThreads(1)
    assert torch.cuda.is_available()
    # Observe the returned dynamic score without changing any metric values or inputs.
    original=DynamicDegree.infer
    motion={}
    def record(self,path):
        val=original(self,path)
        motion[path]=float(val)
        return val
    DynamicDegree.infer=record
    for r in runner_rows:
        assert sha(r['source'])==r['sha256']
    with tempfile.TemporaryDirectory(prefix='wa_subject_') as tmp:
        tmp=Path(tmp)
        index=tmp/'source.json'
        rows={sample(r):r for r in runner_rows}
        atomic_write_json(index,[dict(sample_id=k,generated_video=r['source']) for k,r in rows.items()])
        manifest=prepare(index,tmp,[metric])
        data=json.loads(manifest.read_text())
        for item in data['samples']:
            key=item['sample_id'];r=rows[key]
            folder=Path(item['generated_frames'])
            frames=sorted(folder.glob('*.jpg'))
            assert len(frames)==r['frames'],(key,len(frames),r['frames'])
            # GT has 0-3 extra trailing frames. Use only the prefix shared by all eight panels.
            if len(frames)>r['aligned']:
                assert r['tag']=='GT'
                same=tmp/key;same.mkdir()
                for file in frames[:r['aligned']]:(same/file.name).symlink_to(file)
                item['generated_frames']=str(same)
            assert len(list(Path(item['generated_frames']).glob('*.jpg')))==r['aligned']
        configured=tmp/'aligned.json'
        atomic_write_json(configured,data)
        run_evaluate(configured,tmp,[metric],str(wa/'video_quality/config/config.yaml'))
        vals=json.loads((tmp/'results/metrics'/f'{metric}.json').read_text())['values']
        assert set(vals)==set(rows)
        for item in data['samples']:
            k=item['sample_id'];r=rows[k];d=motion[item['generated_frames']]
            v=vals[k];cosine=v/d if d<=.1213 else v
            assert 0<d<=1 and 0<=v<=1.00001 and cosine<=1.00001
            rec=dict(episode=r['episode'],task=r['task'],method=r['tag'],sha256=r['sha256'],frames=r['aligned'],
                     subject_consistency=v,dynamic_score=d,penalized=d<=.1213,dino_similarity=cosine)
            atomic_write_json(out/(k+'.json'),rec)
            print(k,'score',round(v,6),'motion',round(d,6),flush=True)
def main(phase):
    cards=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    rows=sorted(source,key=lambda r:-r['aligned'])
    jobs=[]
    for i,dev in enumerate(cards):
        work=rows[i::len(cards)]
        if phase=='probe':work=work[:1]
        if phase=='run':work=[r for r in work if not (out/(sample(r)+'.json')).exists()]
        if not work:continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev,PYTHONPATH=str(wa),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        jobs.append(subprocess.Popen([sys.executable,__file__,'worker',*[sample(r)for r in work]],env=env,cwd=wa))
    codes=[p.wait() for p in jobs]
    assert all(c==0 for c in codes),codes
    if phase=='run':
        results=[json.loads((out/(sample(r)+'.json')).read_text()) for r in source]
        assert all(r['sha256']==v['sha256']for r,v in zip(source,results))
        fingerprint={name:sha(wa/'video_quality'/name) for name in ['runner.py','manifest.py','WorldArena/subject_consistency.py','WorldArena/dynamic_degree.py','WorldArena/utils.py','config/config.yaml']}
        result=dict(metric=metric,version=fingerprint,average='mean over equally weighted episodes',rows=results)
        (root/(metric+'.json')).write_text(json.dumps(result,indent=2))
        print('verified',len(results),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':
        byid={sample(r):r for r in source}
        score([byid[k]for k in sys.argv[2:]])
    else:main(sys.argv[1])

