"""Post-checkpoint evaluation on the frozen 12.12 set. Run once per checkpoint.
The input condition contains only the first view and commanded robot kinematics plus the authorized asset ID.
Measured poses and reference pixels enter only the offline metrics.
"""
import argparse,tempfile,os,sys,subprocess as sp,shutil,time,json,contextlib
from pathlib import Path
from rgb_io import rows,pred
s=os.environ
step=sys.argv[1]
assert step in ('3000','4000')
d15='D1.5_Native_CrossSuppression' if float(os.environ.get('D15_NEGATIVE',0)) else 'D1.5_Native'
mode={'d4':'D4_EnactPhys','physx18':'D1_PhysX18','physx_mask':'D2_PhysXMask','physx_transport':'D3_PhysXTransport','physx_firstview':'D3_PhysXFirstView','dual_physics':(d15+'_NoCorrection' if os.getenv('D15_DISABLE_CORRECTION')=='1' else d15)}[s['dvariant']]
root=Path(s['out'])/(step+'step')/mode
root.mkdir(exist_ok=True)
src=Path(s['src']); program=src/'eval_physx.py'
os.chdir(src)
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
        # Keep active DDP processes clear. Prefer unloaded boards.
        if step=='3000':
            avail=sorted(avail,key=lambda i:i<4)
        if avail and host>=14800 and shm>=4096:
            cap=1 if step=='3000' else (3 if host>=39300 else 2 if host>=27500 else 1)
            return avail[:cap],before
        log('waiting for memory',before);time.sleep(1800)
def monitor(card,tag,args,pilot=None,worker=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card))
    if pilot:env['MW_PILOT_DIR']=str(pilot)
    if worker:env['MW_PHYSX_WORKER']='1'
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
def process(action):
    cards,_=choose()
    c=cards[0]
    args=[program,step,action,'full']
    log(action,'pilot',c)
    if not probe([c],'pilot_'+action+'_',args):
        raise RuntimeError('memory pilot failed: '+action)
    once(c,action+'_full',args)
    if action=='restore':
        assert all(pred(root/'C_restored/inference',r).is_file() for r in rows('test'))
        return
    path=root if action=='score' else root/'C_restored'
    summary=json.loads((path/'summary.json').read_text())
    assert summary['complete_episodes']==120 and len(summary['rows'])==120
    log('metrics',action,summary['mean'])

def run():
    # Use the same lock for D1 and D2 to avoid concurrent admissions against
    # the same reported free memory. The other checkpoint stays in the queue.
    import fcntl
    cache=Path(s['native_base'])
    cache.mkdir(exist_ok=True,parents=True)
    log('waiting for evaluation slot',step,mode)
    with (cache/'.gpu_eval.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all(pred(root/'inference',r).is_file()for r in rows('test')):
            sample()
        restored=root/'C_restored'
        if not (root/'summary.json').exists():process('score')
        if not (restored/'inputs.json').exists():process('restore')
        if not (restored/'summary.json').exists():process('score_c')
        raw,post=[json.loads((p/'summary.json').read_text())for p in (root,restored)]
        assert raw['complete_episodes']==post['complete_episodes']==120
        assert raw['checkpoint']==post['checkpoint']
        assert [(r['task'],r['episode'],r['frames']) for r in raw['rows']]==[(r['task'],r['episode'],r['frames']) for r in post['rows']]
        result={'checkpoint':raw['checkpoint'],'episodes':120,'raw':raw['mean'],'restored':post['mean'],
                'delta':{k:post['mean'][k]-v for k,v in raw['mean'].items()}}
        (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        log('verified 120 raw / 120 C',step,result)
if __name__=='__main__':
    try:run()
    except BaseException as err:
        log('blocked',repr(err))
        raise
