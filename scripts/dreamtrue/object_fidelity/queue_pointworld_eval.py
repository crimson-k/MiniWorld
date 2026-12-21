"""Post-checkpoint evaluation on the frozen 12.12 set. Run once per checkpoint.
The input condition contains only the first view and commanded robot kinematics.
Measured poses and reference pixels enter only the offline metrics.
"""
import argparse,tempfile,os,sys,subprocess as sp,shutil,time,json,contextlib
from pathlib import Path
from rgb_io import rows,pred
s=os.environ
step=sys.argv[1]
assert step in ('3000','4000')
root=Path(s['out'])/(step+'step')/'PointWorld18'
root.mkdir(exist_ok=True)
src=Path(s['src']); program=src/'eval_pointworld_motion.py'
os.chdir(src);s['run']=s['pwr'];s['PW_CONTROL']='paired'
os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
def log(*args):
    text=' '.join(map(str,(time.strftime('%Y-%m-%dT%H:%M:%S'),*args)))
    print(text,flush=True)
    (root/'status.txt').write_text(text+'\n')
def resources():
    host=int(next(l.split()[1]for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))//1024
    shm=shutil.disk_usage('/dev/shm').free//1048576
    free=list(map(int,sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).split()))
    return [host,shm]+free
def choose():
    while True:
        before=resources()
        host,shm,*free=before
        avail=sorted([i for i,b in enumerate(free) if b>=22100],key=lambda i:free[i],reverse=True)
        if step=='3000':
            # VAE peer first. Keep throughput of all four DDP ranks aligned.
            avail=sorted(avail,key=lambda i:i<4)
        if avail and host>=14800 and shm>=4096:
            cap=1 if step=='3000' else (3 if host>=39300 else 2 if host>=27500 else 1)
            return avail[:cap],before
        log('waiting for memory',before);time.sleep(1800)
def monitor(card,tag,args,pilot=None,worker=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card))
    if pilot:env['MW_PILOT_DIR']=str(pilot)
    if worker:env['MW_PW_WORKER']='1'
    cmd=[s['mp'],*map(str,args)]
    if pilot:
        env['PROBE_STATS']=str(root/(tag+'_memory.json'))
        cmd=[s['py'],str(Path(s['dc'])/'measure.py'),*cmd]
    with (root/(tag+'.log')).open('a')as f:
        return sp.Popen(cmd,env=env,stdout=f,stderr=sp.STDOUT)
def probe(cards,tag,command):
    with contextlib.ExitStack()as stack:
        paths=[Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='.verify-',dir=root)))for c in cards]
        tasks=[monitor(c,tag+str(c),command,t)for c,t in zip(cards,paths)]
        status=[p.wait()for p in tasks]
        if any(status):raise RuntimeError((tag,cards,status))
        rec=[json.loads((root/f'{tag}{c}_memory.json').read_text())for c in cards]
        log(tag,cards,'low/stats',[r['min_free_MiB']for r in rec])
        return all(r['min_free_MiB'][0]>4600 and r['min_free_MiB'][1]>1700 and r['min_free_MiB'][2]>3400 for r in rec)
def once(card,name,args):
    ret=monitor(card,name,args).wait()
    if ret:raise RuntimeError((name,ret))
def sample():
    cards,pre=choose();log('forecast sampling trial',cards,'available MiB',pre)
    # All workers render a complete longest sequence under concurrent load.
    while True:
        try:ok=probe(cards,'pilot_sample_', [program,step,'sample','probe'])
        except RuntimeError:
            if len(cards)==1:raise
            ok=False
        if ok:break
        if len(cards)>1:cards=cards[:-1]
        else:
            log('waiting after pilot');time.sleep(1800)
            cards,_=choose();cards=cards[:1]
    log('generating',step,cards)
    tasks=[monitor(c,'sample_'+str(c),[program,step,'sample','full'],worker=True)for c in cards]
    status=[p.wait()for p in tasks]
    missing=[r for r in rows('test')if not pred(root/'inference',r).is_file()]
    if missing:
        log('retry missing',len(missing),status)
        cards,_=choose();c=cards[0]
        if not probe([c],'retry_sample_', [program,step,'sample','probe']):raise RuntimeError('unsafe retry')
        once(c,'sample_retry',[program,step,'sample','full'])
    assert len(rows('test'))==120 and all(pred(root/'inference',r).is_file()for r in rows('test'))
def score():
    log('scoring')
    cards,_=choose();c=cards[0]
    # Score a completed true held-out prediction, not the timing pilot.
    with tempfile.TemporaryDirectory(dir=root,prefix='.score-')as t:
        args=[program,step,'score','full']
        if monitor(c,'pilot_score',args,t).wait():raise RuntimeError('score test')
        stats=json.loads((root/'pilot_score_memory.json').read_text())
        if min(stats['min_free_MiB'][0],stats['min_free_MiB'][2])<3200:raise RuntimeError('score pilot memory')
    once(c,'score_full',[program,step,'score','full'])
    summary=json.loads((root/'summary.json').read_text())
    assert summary['complete_episodes']==120 and len(summary['rows'])==120
    log('metrics',summary['mean'])
    cmd=[src/'probe_b_offline_pairs.py',root/'inference',root/'observed']
    if not probe([c],'pilot_motion_',cmd+['--probe']):raise RuntimeError('pose memory')
    once(c,'observe_full',cmd)
    check=[src/'probe_b_motion_diagnostics.py','--extra','PointWorld'+step,root/'observed']
    if step=='3000':check+=['--extra','B3000',Path(s['cause'])/'readout_B3000']
    once(c,'motion_metrics',check+['--save',root/'motion.json'])
    log('verified all 120',step,summary['mean'])
if __name__=='__main__':
    try:
        sample()
        score()
    except BaseException as err:
        log('blocked',repr(err))
        raise

