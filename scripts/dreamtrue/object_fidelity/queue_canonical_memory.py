"""Evaluate both memory checkpoints on the training device; restore optimizer and memory after 3000."""
import os,json,sys,subprocess,time,shutil
from pathlib import Path
run=Path(os.environ['run'])
dest=Path(os.environ['out'])
src=Path(os.environ['src'])
measure=Path(os.environ['dc'])/'measure.py'
py=sys.executable
gpu=os.environ['CUDA_VISIBLE_DEVICES']
def capacity():
    return [int(next(s.split()[1] for s in open('/proc/meminfo')if s.startswith('MemAvailable:')))//1024,shutil.disk_usage('/dev/shm').free//1048576,int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))]
def room(need):
    while not all(x>y for x,y in zip(capacity(),need)) or shutil.disk_usage(run).free<24*1024**3:
        print('waiting for resources',capacity(),need,flush=True);time.sleep(1800)
group=os.getenv('CANONICAL_PERCENT')
if group:assert group in ('05','10','20') and run.name.endswith('grad'+group)
def folder(n):
    return dest/(str(n)+'step')/('CanonicalMemory'+('_G'+group if group else ''))

def evaluate(n):
    root=folder(n)
    room([12500,3000,26500])
    for stage in ('sample','score'):
        for phase in ('probe','full'):
            tag=stage+'_'+phase
            stats=root/(tag+'_memory.json')
            (root/'status.txt').write_text(tag)
            with (root/(tag+'.log')).open('a') as log:
                subprocess.run([py,measure,py,src/'eval_canonical_memory.py',str(n),stage,phase],
                               env=dict(os.environ,PROBE_STATS=str(stats)),stdout=log,stderr=subprocess.STDOUT,check=True)
            r=json.loads(stats.read_text())
            print(n,tag,r,flush=True)
            if phase=='probe':
                room([max(v+d,z) for v,d,z in zip(r['peak_delta_MiB'],(4000,1200,4500),(8500,2400,12000))])
    assert json.loads((root/'summary.json').read_text())['complete_episodes']==120
    (root/'status.txt').write_text('completed')
if __name__=='__main__':
    for n in (3000,4000):
        root=folder(n)
        root.mkdir(parents=True,exist_ok=True)
        if not (root/'status.txt').exists():(root/'status.txt').write_text('waiting_for_checkpoint')
    print('Registered 3000 and 4000, canonical memory, fixed seed 42. GPU',gpu,flush=True)
    while (run/'status.txt').read_text().strip()!='ready_3000':
        if 'failed' in (run/'status.txt').read_text():raise RuntimeError('training interrupted')
        time.sleep(10)
    for n in (3000,4000):
        if n==4000:
            room([20000,4000,51500])
            (run/'status.txt').write_text('training_to_4000')
            with (run/'train.log').open('a') as log:
                rc=subprocess.run([py,measure,py,src/'train_canonical_memory.py','4000'],env=dict(os.environ,PROBE_STATS=str(run/'train4000_memory.json')),stdout=log,stderr=subprocess.STDOUT)
            if rc.returncode:
                (run/'status.txt').write_text('failed_resume_4000');rc.check_returncode()
            (run/'status.txt').write_text('ready_4000')
        try:evaluate(n)
        except Exception:
            import traceback
            traceback.print_exc()
            (folder(n)/'status.txt').write_text('failed_'+(folder(n)/'status.txt').read_text())
    print('queue ended',flush=True)
