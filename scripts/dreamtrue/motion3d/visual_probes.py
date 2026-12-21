"""Frozen, image-only object reader and command-only robot geometry. No simulator motion observations."""
import json,os,sys,time
from pathlib import Path
import numpy as np, torch,cv2
sys.path.insert(0,os.environ["src"])
from surface_reader import SurfaceReader
T=Path(os.environ['dtmp'])
D=Path(os.environ['data'])
F=Path(os.environ['dc'])
M=Path(os.environ['mem'])
def read_model():
    model=SurfaceReader()
    blob=torch.load(M/'silhouette.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(blob['net'],strict=True)
    return model.cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
def img(x):
    return torch.from_numpy(np.ascontiguousarray(x)).cuda().permute(0,3,1,2).float()/255.
def loadcase(row,s,framepath=None):
    assert row["split"]=="train"
    name=row["task"]+"__"+str(row["episode_index"])
    f=F/'frames_fk'/(name+'.npy')
    c=cv2.VideoCapture(str(D/row['video']),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert c.isOpened()
    a=[]
    for j in range(s+125):
        ok,x=c.read();assert ok
        if j==0:first=x.copy()
        if j>=s:a.append(x)
    c.release()
    if framepath is not None:a=np.load(framepath)[:,:,:,::-1].copy()
    return np.stack(a),first[None],np.load(f,mmap_mode='r')[s:s+125].copy(),np.load(F/'fk'/(name+'.npz'))['xf'][s:s+125]
def masks(model,rgb,first,fk):
    v=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for a,b in zip(rgb.split(16),fk.split(16)):
            v.append(model(a,first.expand(len(a),-1,-1,-1),b).float().sigmoid())
    return torch.cat(v)
