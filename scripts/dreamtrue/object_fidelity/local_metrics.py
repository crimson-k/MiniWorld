"""Run the same GT-object diagnostics after predictions have closed. Never imported during inference."""
from measure_objects import *
from rgb_io import R
step,phase=sys.argv[1:3]
groups={}
for name in 'BC':
    groups[name]=O/(step+'step')/name/'inference'
    for variant in ['control','recovered','control_zero','recovered_zero']:
        groups[name+'_'+variant]=R/(name+step)/variant
sample=read_rows('test')
assert len(sample)==120 and all(pred(path,r).is_file() for path in groups.values() for r in sample)
evaluate(sample,groups,R/('local_'+step+'.json'),phase=='probe',4)
