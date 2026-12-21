"""Offline scoring on one training-development pair per task. Never feed spatial labels into generation."""
from measure_objects import *
from pathlib import Path
from rgb_io import rows
p=Path(os.environ['mem'])
step,name,phase=sys.argv[1:4]
dv=rows('dev')
ids={min(str(r['pair'])for r in dv if r['task']==task)for task in {r['task']for r in dv}}
cases=[r for r in dv if str(r['pair']) in ids]
assert len(cases)==12 and len({r['task']for r in cases})==6
groups={'C':X/('train_C'+step),'B':p/('train_render'+step)}
base=p/('dev_'+name+step)
options=json.loads((base/'config_0.json').read_text())['keys']
groups.update({k:base/k for k in options})
if phase=='probe':cases=[r for r in cases if all(pred(d,r).is_file()for d in groups.values())]
assert cases and all(pred(d,r).is_file() for d in groups.values()for r in cases)
evaluate(cases,groups,p/('dev_score_'+name+step+'.json'),phase=='probe',2)
