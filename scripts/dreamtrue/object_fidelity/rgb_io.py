"""Shared frame I/O. The inference loader exposes only generated RGB, initial image, and commanded robot RGBA."""
import hashlib, json, os
from pathlib import Path
import cv2
import numpy as np

cv2.setNumThreads(1)
D=Path(os.environ['data'])
O=Path(os.environ['out'])
X=Path(os.environ['ex'])
R=Path(os.environ['rgb'])
FK=Path(os.environ['dc'])/'frames_fk'
manifest=json.loads((FK/'commands.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert manifest['stats']==sha(D/'stat.json')
assert json.loads((D/'stat.json').read_text())['action_type']=='robotwin_joint_commands_v2'

def rows(part):
    f=D/'metadata_test.jsonl' if part=='test' else X/f'{part}.jsonl'
    fields=('task','source_episode_index','episode_index','pair','raw_length','action','video','split')
    return [{k:r[k] for k in fields} for r in map(json.loads,f.read_text().splitlines())]

def key(r):
    return r['task']+'__'+str(r['episode_index'])

def pred(folder,r):
    return folder/'pred'/r['task']/('episode'+str(r['source_episode_index'])+'.mp4')

def length(r):
    return 1+4*((r['raw_length']-1)//4)

def read_video(path,ids):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.01,path
    seq=np.empty((len(ids),240,320,3),np.uint8)
    try:
        j=-1
        for k,f in enumerate(ids):
            while j<f:
                assert cap.grab(),(path,f)
                j+=1
            ok,a=cap.retrieve()
            assert ok and a.shape==(240,320,3)
            seq[k]=a
    finally:
        cap.release()
    return seq

def robot(r,ids):
    name=key(r)+'.npy'
    assert manifest['actions'][name]==sha(D/r['action'])
    arm=np.load(FK/name,mmap_mode='r',allow_pickle=False)
    assert arm.shape==(r['raw_length'],240,320,4)
    return np.ascontiguousarray(arm[ids])

def inputs(row,source):
    assert row['split']=='test'
    n=length(row)
    first=read_video(D/row['video'],[0])
    generation=read_video(pred(source,row),range(n))
    return generation,first,robot(row,range(n))
