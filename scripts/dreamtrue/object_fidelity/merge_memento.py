"""Verify Memento subject-score shards against a sealed input list, then combine."""
import sys, json, statistics, collections, hashlib
from pathlib import Path
from score_memento import group,sha,atomic,SETTINGS
def merge(manifest,output,parts):
    records=json.loads(manifest.read_text())
    signature=sha(manifest)
    data=[json.loads(f.read_text()) for f in parts]
    cfg=data[0]['configuration']
    assert all(x['configuration']==cfg==SETTINGS and x['manifest_sha256']==signature and x['code_sha256']==data[0]['code_sha256'] for x in data)
    supplied=[r for x in data for r in x['rows']]
    byid={r['sample_id']:r for r in supplied}
    assert len(records)==len(byid)==len(supplied)
    ordered=[]
    keys={}
    for expected in records:
        row=byid[expected['sample_id']]
        for k in ('tag','task','episode','source','frames','sha256'):
            if k in expected:assert row[k]==expected[k],(expected,row,k)
        identity=(row['task'],row['episode'])
        assert row['frames']==keys.setdefault(identity,row['frames'])
        for suf in ['', '_stride4']:
            sc=row['subject_consistency'+suf]
            assert -1.00001<=sc<=1.00001 and abs(sc-(row['adjacent'+suf]+row['first'+suf])*.5)<1.e-10
        ordered.append(row)
    assert len({x['signature'] for x in ordered})==1
    summary=group(ordered)
    assert all(x['n']==len(keys) for x in summary.values()),summary
    by_task={t:group([x for x in ordered if x['task']==t]) for t in sorted(set(r['task'] for r in ordered))}
    report={**data[0],'summary':summary,'by_task':by_task,'rows':ordered}
    if all('task_success' in x for x in ordered):
        report['by_success']={str(truth):group([x for x in ordered if x['task_success']==truth]) for truth in [True,False]}
    atomic(output,report)
    for k,v in sorted(summary.items(),key=lambda pair:-pair[1]['subject_consistency']):
        print(k,v['n'],*(round(v[n],7)for n in ['subject_consistency','subject_consistency_stride4','adjacent','first']))
if __name__=='__main__':
    manifest,output,count=sys.argv[1:]
    output=Path(output)
    parts=[output.with_name(output.stem+'_'+str(i)+'.json')for i in range(int(count))]
    merge(Path(manifest),output,parts)

