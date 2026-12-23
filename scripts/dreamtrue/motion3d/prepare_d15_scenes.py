"""Rebuild deployable initial scene inputs, before settling. No reference trajectories."""
import hashlib, os, json, resource, time, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
from initial_pose_single0 import setup_db,register,IDS,img,D,key
from robotwin_contact_calibration import estimate_box

def read_record(r):
    k=key(r)
    f=D/r['action']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==commands[k+'.npy']
    cmd=np.stack(pq.read_table(f,columns=['action'],use_threads=False)['action'].to_pylist()).astype(float)
    assert cmd.shape==(r['raw_length'],14) and np.isfinite(cmd).all()
    with np.load(Path(os.environ['cause'])/'initial'/(k+'.npz'))as z:
        obs={s:z[s]for s in ('top','location','prob')}
    obs['identifier']=asset=IDS['ids'][k]
    im=img(r)
    a,kind=register(im,obs)
    boxes=[[np.asarray(h).tolist(),np.asarray(p).tolist()]for h,p in estimate_box(im)if np.linalg.norm(p[:2]-a[:2])>max(h)*1.5]
    return k,dict(asset=asset,cmd=cmd.tolist(),init=a.tolist(),boxes=boxes,split=r['split'],cmd_sha=commands[k+'.npy'])

if __name__=='__main__':
    commands=json.loads((Path(os.environ['dc'])/'frames_fk/commands.json').read_text())['actions']
    pool=sorted([{s:r[s]for s in ('task','episode_index','action','video','raw_length','split')}for part in ('train','test')for r in map(json.loads,(D/f'metadata_{part}.jsonl').read_text().splitlines())],key=lambda r:-r['raw_length'])
    assert len(pool)==600 and D.resolve()==Path(os.environ['data']).resolve()
    trial='--probe' in sys.argv
    t=time.time()
    with Pool(6,setup_db)as workers: rows=dict(workers.imap(read_record,pool[:12]if trial else pool))
    print(len(rows),time.time()-t,'sec; max rss MiB main/worker',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss//1024)
    if not trial:
        assert len(rows)==600
        with Path(os.environ['D15_SCENES']).open('x')as f:json.dump(rows,f,allow_nan=False,separators=(',',':'))
