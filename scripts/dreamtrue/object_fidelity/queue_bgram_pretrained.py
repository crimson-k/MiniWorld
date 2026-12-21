"""Pair the two evaluation modes on GPU 2 at each saved checkpoint."""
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
def pair(n):
    jobs=[]
    for mode in ('plain','r19'):
        root=dest/(str(n)+'step')/('BgramTrain_'+mode)
        jobs.append((mode,root))
        (root/'status.txt').write_text('waiting_for_checkpoint')
    return jobs
jobs={i:pair(i) for i in (3000,4000)}
def parallel(n,phase):
    ps=[]
    for mode,root in jobs[n]:
        (root/'status.txt').write_text(phase)
        with (root/(phase+'.log')).open('a') as log:
            ps.append(subprocess.Popen([py,measure,py,src/'eval_bgram_pretrained.py',str(n),mode,phase.split('_')[0],phase.split('_')[1]],env=dict(os.environ,PROBE_STATS=str(root/(phase+'_memory.json'))),stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait()for p in ps]
    if any(codes):
        for c,(_,root) in zip(codes,jobs[n]):
            (root/'status.txt').write_text(phase+('_failed' if c else '_ok'))
        raise RuntimeError((phase,codes))
    reports=[json.loads((root/(phase+'_memory.json')).read_text())for _,root in jobs[n]]
    print(n,phase,reports,flush=True)
    return reports
def evaluate(n):
    room([20000,3500,38500])
    for stage in ('sample','score'):
        stats=parallel(n,stage+'_probe')
        safe=[max(x)+m for x,m in zip(zip(*(r['peak_delta_MiB']for r in stats)),(4000,1000,4000))]
        room(safe)
        parallel(n,stage+'_full')
    for mode,root in jobs[n]:
        assert json.loads((root/'summary.json').read_text())['complete_episodes']==120
        (root/'status.txt').write_text('completed')
if __name__=='__main__':
    print('Queued paired evaluation checkpoints 3000,4000',flush=True)
    while (run/'status.txt').read_text().strip()!='ready_3000':
        if 'failed' in (run/'status.txt').read_text():raise RuntimeError('training interrupted')
        time.sleep(10)
    for n in (3000,4000):
        if n==4000:
            room([21000,4500,56500])
            (run/'status.txt').write_text('training_to_4000')
            with (run/'train.log').open('a') as log:
                subprocess.run([py,measure,py,src/'train_bgram_pretrained.py','4000'],env=dict(os.environ,PROBE_STATS=str(run/'train4000_memory.json')),stdout=log,stderr=subprocess.STDOUT,check=True)
            (run/'status.txt').write_text('ready_4000')
        try:evaluate(n)
        except Exception:
            import traceback
            traceback.print_exc()
            (run/('eval_failed_'+str(n))).write_text('check pair_queue.log')
    print('queue ended',flush=True)
