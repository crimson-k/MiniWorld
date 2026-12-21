"""Re-use the original MiniWorld score_one without touching run summaries."""
import json,sys,time,hashlib
from common import *
from concurrent.futures import ThreadPoolExecutor
name,step,phase=sys.argv[1:4]
sys.argv=[sys.argv[0],"C","5",step]
from scripts.dreamtrue import eval_robotwin6 as e
assert e.dataset.resolve()==D.resolve()
assert len(e.rows)==120 and e.rows==read_rows('test')
dest=X/name
spec=json.loads((dest/'methods.json').read_text())
where={tag:X/p for tag,p in spec.items()}
group=sorted(e.rows,key=nframes,reverse=True)[:2] if phase=='probe' else e.rows
result=dict()
for label,base in where.items():
    with ThreadPoolExecutor(2) as p:
        records=list(p.map(lambda r:e.score_one(base,r),group))
    mean=np.mean([a[-1]for a in records])
    result[label]=dict(episodes=records,n=len(records),mean=mean)
    print(step,label,len(records),mean,flush=True)
if phase!='probe':
    (dest/'full_psnr.json').write_text(json.dumps(dict(results=result,metric=str(e.__file__),sha256=hashlib.sha256(P(e.__file__).read_bytes()).hexdigest()),indent=2))

