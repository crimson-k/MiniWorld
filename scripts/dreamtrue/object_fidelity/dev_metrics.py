"""Evaluate paired development runs only. Simulation labels never cross into generation."""
from measure_objects import *
from pathlib import Path
from rgb_io import rows
p=Path(os.environ['mem'])
step,name,kind,phase=sys.argv[1:5]
groups={'C':X/('train_C'+step)}
if kind=='texture':
    base=p/('dev_'+name+step)
    spec=json.load(open(base/'config.json'))
    groups.update({k:base/k for k in spec['tags']})
elif kind=='gate':
    groups[name]=p/('train_'+name+step)
else:
    groups.update({k:p/f for k,f in json.load(open(p/(name+'.json'))).items()})
dev=rows('dev')
assert len(dev)==48 and not {i['pair'] for i in dev}&{i['pair']for i in rows('test')}
assert all(pred(folder,r).is_file()for folder in groups.values() for r in dev)
evaluate(dev,groups,p/('dev_score_'+name+step+'.json'),phase=='probe',3)
