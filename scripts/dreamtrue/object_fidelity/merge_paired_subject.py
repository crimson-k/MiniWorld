"""Verify offline paired-subject score shards, aggregate by video, task and real outcome."""
import json,sys,os,statistics
from pathlib import Path
from score_paired_subject import group,sha,atomic,SETTINGS,identity
def merge(where,name,count=3):
    base=where/(name+'_inputs.json')
    ref=where/'base_inputs.json'
    gt={identity(x):x for x in json.loads(ref.read_text())if x['tag']=='GT'}
    frames=json.loads(base.read_text())
    data=[json.loads((where/(name+'_'+str(i)+'.json')).read_text())for i in range(count)]
    assert all(d['configuration']==SETTINGS and d['manifest_sha256']==sha(base) and d['code_sha256']==sha(Path(__file__).with_name("score_paired_subject.py")) for d in data)
    expected={x['sample_id']:x for x in frames}
    rows=[r for d in data for r in d['rows']]
    byid={r['sample_id']:r for r in rows}
    assert len(expected)==len(byid)==len(frames)==len(rows)
    ordered=[]
    for v in frames:
        x=byid[v['sample_id']]
        assert all(v[k]==x[k]for k in ('source','task','tag','frames','episode','sha256'))
        truth=gt[identity(x)]
        assert x['gt_sha256']==truth['sha256'] and x['frames']==truth['frames']
        assert (x['tag']=='GT')==(x['sha256']==truth['sha256'])
        for suffix in ('','_stride4'):
            a,b,s=(x[n+suffix] for n in ('adjacent','same_frame','subject_consistency'))
            assert max(abs(a),abs(b))<1.0000001 and abs(s-(a+b)*.5)<1.e-10
            if x['tag']=='GT':assert abs(b-1)<1.e-10
        if name=='edge_control':
            assert x['tag'] in ('Control','Edge')
            x['file']=str(x['episode'])+'_'+x['tag']+'.mp4'
        ordered.append(dict(x,task_success=truth['task_success'],gt_source=truth['source']))
    stats=group(ordered)
    assert all(v['n']==len({identity(x)for x in ordered})for v in stats.values())
    by_task={k:group([x for x in ordered if x['task']==k])for k in sorted({x['task'] for x in ordered})}
    outcomes={str(ok):group([x for x in ordered if x['task_success']==ok])for ok in (True,False)}
    report=dict(data[0],summary=stats,rows=ordered,by_task=by_task,by_success=outcomes)
    atomic(where/(name+'.json'),report)
    for key,row in stats.items():print(key,row['n'],*[round(row[k],7)for k in ('subject_consistency','adjacent','same_frame','subject_consistency_stride4')])
if __name__=='__main__':
    for name in sys.argv[1:]:merge(Path(os.environ['pairout']),name)

