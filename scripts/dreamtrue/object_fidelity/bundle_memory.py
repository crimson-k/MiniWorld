"""Export synchronised rollout comparisons with original manifests and official paired scores."""
import json, os, sys, zipfile
from pathlib import Path
from rgb_io import rows,key,pred,sha,length,R,D,O
from hashlib import sha256

mem=Path(os.environ['mem'])
def digest(path):
    x=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):x.update(block)
    return x.hexdigest()

def package(name,stage):
    assert name.isalnum() and stage in ('probe','run')
    p=mem/(name+'_locked.json')
    plan=json.load(p.open())
    assert sha(R/'restorer.pt')==plan['frozen_R']
    assert all(sha(Path(k+'.py'))==v for k,v in plan['code'].items())
    assert all(sha(mem/k)==v for k,v in plan['models'].items())
    labels=plan['outputs']
    cases=sorted(rows('test'),key=length,reverse=True)
    assert len(cases)==120 and all(r['split']=='test'for r in cases)
    path=mem/('memory_'+name+'_1216.zip')
    if stage=='run':assert not path.exists()
    meta=dict(protocol=plan,sha=sha(p),steps={})
    if stage=='probe':
        cases=cases[:2]
        tmp=Path(os.devnull)
    else:
        tmp=path.with_suffix('.pending')
        assert not tmp.exists()
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED)as z:
        for step in ('3000','4000'):
            src=mem/('test_'+name+step)
            report=json.load((src/'closed_metrics.json').open())
            assert report['protocol']==meta['sha'] and report['scorer']==plan['code']['score_stream']
            index={(r['task'],r['ep']):r for r in report['results']}
            assert len(index)==120
            for row in cases:
                task=row['task'];ep=row['source_episode_index'];n=length(row)
                entry=index[task,ep]
                assert entry['pair']==row['pair']and entry['t']==n
                for label,method in labels.items():
                    original=pred(src/method,row)
                    dest=f'{step}/videos/{task}/{ep}_{label}.mp4'
                    v=entry['metrics'][label]
                    assert len(v['db'])==n and v['sha256']==sha(original)
                    assert original.stat().st_size>1000
                    z.write(original,dest)
            meta['steps'][step]=report
        wa=mem/('wa_'+name)/'six_views4000'/'object_consistency'/'subject_consistency.json'
        if stage=='run' or wa.exists():
            result=json.load(wa.open())
            index={(r['task'],r['ep']):r for r in meta['steps']['4000']['results']}
            for row in result['rows']:
                v=index[row['task'],row['episode']]['metrics'][row['method']]
                assert v['sha256']==row['sha256']
            meta['wa']=result
        z.writestr('media.json',json.dumps(meta,ensure_ascii=False,allow_nan=False,separators=(',',':')),compress_type=zipfile.ZIP_DEFLATED)
        assert len(z.namelist())==len(cases)*2*len(labels)+1
    if stage=='run':
        with zipfile.ZipFile(tmp)as z:assert z.testzip() is None
        tmp.rename(path)
        print('Ready',path.name,path.stat().st_size,digest(path))
    else: print('Media path and hash probe complete')
if __name__=='__main__':package(*sys.argv[1:3])
