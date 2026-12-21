"""Prepare paired data strictly from the 480 training episodes, never the test cameras."""
import json,os,sys,subprocess as sp,random,shutil,time
from pathlib import Path as P
import numpy as np
D=P(os.environ['data']);out=P(os.environ['out']);X=P(os.environ['ex']);dc=P(os.environ['dc'])
def read(s):return list(map(json.loads,(D/f'metadata_{s}.jsonl').read_text().splitlines()))
train,test=read('train'),read('test')
def keys(L):return {(r["task"],r["source_episode_index"]) for r in L}
assert len(keys(train))==480 and len(keys(test))==120 and not(keys(train)&keys(test))
assert not set(r['pair'] for r in train)&set(r['pair'] for r in test)
# Paired clips from one scene always stay together. Last 4 pairs/task for development only.
tasks=sorted(set(r['task'] for r in train))
lists=[]
for t in tasks:
    groups=sorted(set(r['pair'] for r in train if r['task']==t))
    assert len(groups)==40
    random.Random(1633).shuffle(groups)
    lists.append(groups)
order=[r for i in range(40) for g in lists for r in train if g[i]==r['pair']]
assert len(order)==480
if sys.argv[1]=='init':
    for name,subset in [('fit',order[:432]),('dev',order[432:])]:
        (X/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in subset))
    sys.exit()
name,idx,cards,step,part=sys.argv[1:]
idx=int(idx);cards=int(cards)
# Stratified small batches, begin with development evidence to choose settings.
parts=[order[432:]+order[:96],order[96:240],order[240:432]]
subset=parts[int(part)]
# Distribute evenly by task and success/perturbation, save fixed worker manifests.
random.Random(139).shuffle(subset)
subset=sorted(subset,key=lambda r:-r['raw_length'])[idx::cards]
folder=X/f'train_C{step}';folder.mkdir(exist_ok=True)
source=json.load(open(out/f'{step}step/C/launch.json'))
args=source['args'].copy()
args[0]=sys.executable
def put(k,v):args[args.index('--'+k)+1]=str(v)
def run(rows,phase):
    key=f'{name}_{idx}_{phase}'
    path=folder/(key+'.jsonl')
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    put('dataset_metadata_path',path);put('sample_num_videos',len(rows));put('sample_dir',folder)
    put('vae_checkpoint',os.environ['VAE'])
    report=folder/(key+'_mem.json')
    env=dict(os.environ,PROBE_STATS=str(report))
    print(time.ctime(),key,len(rows),flush=True)
    with (folder/(key+'.log')).open('a') as f:
        sp.run([sys.executable,dc/'measure.py',*args,'--robotwin_work_queue','--appearance_train_pairs'],env=env,stdout=f,stderr=sp.STDOUT,check=True)
    meta=json.load(open(report))
    print(time.ctime(),meta,flush=True)
    assert meta['exit']==0 and min(meta['min_free_MiB'])>1800
    for r in rows:
        p=folder/'pred'/r['task']/f"episode{r['source_episode_index']}.mp4"
        assert p.is_file() and p.stat().st_size>1000,p
time.sleep(idx*3)
run(subset[:1],"probe")
run(subset,"roll")
print('complete',time.ctime(),flush=True)

