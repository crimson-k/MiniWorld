"""Visual inputs from cached emitted frames. Only the loss path sees annotations."""
from carry_surface import datasets,pathof
from rgb_io import key,length,read_video,D
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path as P
import numpy as np,torch,os,time
def training_crops(split):
    seq=[row for row in datasets()if row[0]==split]
    assert len(seq)==96
    def one(record):
        part,s,_,row=record
        assert row['split']=='train'
        with np.load(pathof(part,s,row))as f:
            sig=f['signal'][:,:9]
            rect=f['rect']
        with np.load(P(os.environ['scene'])/'gt'/(key(row)+'.npz'))as f:
            gt=f['x']
        x,y=rect[0]
        first=read_video(D/row['video'],[0])[0,y:y+128,x:x+128]
        sig[0,6:9]=first.transpose(2,0,1)
        yy,xx=np.mgrid[0:128,0:128]
        label=gt[np.arange(len(rect))[:,None,None],rect[:,1,None,None]+yy,rect[:,0,None,None]+xx]
        targets=np.concatenate((label[...,:3],label[...,7:8]),3).transpose(0,3,1,2)
        return torch.from_numpy(np.concatenate((sig,targets),1))
    cum=np.cumsum([0]+[(length(r)+3)//4 for _,_,_,r in seq])
    result=torch.empty((int(cum[-1]),13,128,128),device='cuda',dtype=torch.uint8)
    starts=torch.empty(len(result),device='cuda',dtype=torch.long)
    when=time.monotonic()
    with ThreadPoolExecutor(2)as tp:
        tasks={j:tp.submit(one,d)for j,d in enumerate(seq[:3])}
        for j in range(len(seq)):
            value=tasks.pop(j).result()
            if j+3<len(seq):tasks[j+3]=tp.submit(one,seq[j+3])
            lo,hi=cum[j:j+2];result[lo:hi].copy_(value);starts[lo:hi]=int(lo)
    print(split,len(result),round(time.monotonic()-when,3))
    return result,starts,[key(r)for _,_,_,r in seq]
