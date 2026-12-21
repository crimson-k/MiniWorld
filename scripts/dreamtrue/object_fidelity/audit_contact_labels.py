"""Evaluate contact signals only after predictions are written."""
from common import D,key,read_rows
import numpy as np,os,sys
from pathlib import Path
root=Path(os.environ["runroot"])
for method in sys.argv[1:]:
    obs=[];pred=[]
    for r in read_rows("dev"):
        with np.load(root/method/(key(r)+".npz")) as f:x=f["contact"]
        with np.load(D/r["reward"])as d:y=np.stack([d[w][:len(x),0]>0 for w in ("gripper_contact_count","bilateral_contact","gripper_holds")],-1)
        obs.append(y.reshape(-1,3));pred.append(x.reshape(-1,3))
    x=np.concatenate(pred)>.5;y=np.concatenate(obs)
    truepos=(x&y).sum(0);pr=truepos/x.sum(0).clip(1);rc=truepos/y.sum(0).clip(1)
    print(method,len(x),'positive',y.sum(0),'correct',np.mean(x==y,0).round(4),'precision',pr.round(4),'recall',rc.round(4),'f1',(2*pr*rc/(pr+rc).clip(.0001)).round(4))

