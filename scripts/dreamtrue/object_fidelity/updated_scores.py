"""Evaluate a new development-only memory variant without decoding identical controls again."""
from measure_objects import *
from pathlib import Path
from rgb_io import rows
from concurrent.futures import ThreadPoolExecutor
import os,json,time,sys
p=Path(os.environ['mem'])
step,name,kind,phase=sys.argv[1:5]
assert kind=='all' and step in ('3000','4000')
allruns=json.loads((p/(name+'.json')).read_text())
old=json.loads((p/('ink'+step+'.json')).read_text())
cache=json.loads((p/('dev_score_ink'+step+step+'.json')).read_text())
reuse={'B':'B','M':'atlas_focusink','MR':'recent','C':'C'}
for key,prev in reuse.items():
    if key!='C':assert allruns[key]==old[prev]
runs={k:p/v for k,v in allruns.items()if k not in reuse}
dev=rows('dev')
assert len(dev)==48 and not {r['pair']for r in dev}&{r['pair']for r in rows('test')}
index={(row['task'],row['ep']):row for row in cache['results']}
assert len(index)==48
def once(row):
    r=score(row,runs,row['split'])
    v=index[r['task'],r['ep']]
    assert v['t']==r['t']
    for a,b in reuse.items():
        r['metrics'][a]=v['metrics'][b]
    assert len({t['count']for t in r['metrics'].values()})==1
    return r
if phase=='probe':dev=sorted(dev,key=nframes,reverse=True)[:3]
t=time.monotonic()
report=[]
with ThreadPoolExecutor(3)as pool:
    for i,row in enumerate(pool.map(once,dev)):
        report.append(row)
        if i%6==2:print(i+1,len(dev),round(time.monotonic()-t,1),flush=True)
s=summary(report,list(reuse)+list(runs))
if phase=='run':
    file=p/('dev_score_'+name+step+'.json')
    assert not file.exists()
    file.with_suffix('.part').write_text(json.dumps(dict(stats=s,results=report),indent=2))
    file.with_suffix('.part').replace(file)
print('seconds',time.monotonic()-t)
