"""Independent visible tip and axis measurement for the yellow/black hammer.
Angles in image coordinates: positive when the lower (yellow) end is farther
right than the upper shaft. Offline only. Occluded/unreadable frames are NaN.
"""
from pathlib import Path
from rgb_io import read_video,key,D,rows
import numpy as np,cv2,sys,os,json
cv2.setNumThreads(1)
root=Path(os.environ['cause'])
tmp=Path(os.environ['cwork'])
A=np.arange(-84,85,dtype='f')
V=np.stack([-np.sin(np.deg2rad(A)),-np.cos(np.deg2rad(A))],-1)
U=V[:,::-1].copy()
U[:,0]*=-1
DISTS=np.arange(8,43,2,dtype='f')
OFFSET=(V[:,None,None]*DISTS[None,:,None,None]+U[:,None,None]*np.array([-11,-4,-2,0,2,4,11],dtype='f')[None,None,:,None])
def measure(bgr):
    hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    color=cv2.inRange(hsv,(15,74,80),(39,255,255))
    n,l,stat,c=cv2.connectedComponentsWithStats(color,8)
    valid=[i for i in range(1,n)if 15<=stat[i,-1]<=800 and max(stat[i,2:4])<=39]
    if not valid:return [None]*6
    best=max(valid,key=lambda i:stat[i,-1])
    x,y=c[best]
    roi=OFFSET+np.float32([x,y])
    pix=cv2.remap(hsv[:,:,2],roi[...,0].reshape(-1,7),roi[...,1].reshape(-1,7),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=255).reshape(roi.shape[:-1]).astype('f')
    ctr=np.clip((147-pix[...,1:-1])/75,0,1).mean(-1)
    border=np.clip((pix[...,::6]-125)/95,0,1).mean(-1)
    scores=ctr*(.18+border*.82)
    avg=np.average(scores,axis=1,weights=np.linspace(1,.24,len(DISTS)))
    k=int(avg.argmax())
    a=float(A[k])if avg[k]>.5 and (ctr[k]>.7).sum()>=7 else None
    return [float(x),float(y),a,int(stat[best,-1]),float(avg[k]),int((ctr[k]>.7).sum())]
def record(row,tag):
    label=key(row)
    path=root/'hammer_axis'/tag/(label+'.json')
    if path.is_file():return np.array(json.loads(path.read_text()),float)
    if tag=='GT':rgb=read_video(D/row['video'],range(int(row['raw_length'])))
    else:
        source=tmp/tag/(label+'.npy')
        if not source.is_file():return None
        rgb=np.load(source,mmap_mode='r')
    vals=[measure(frame) for frame in rgb]
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(vals,allow_nan=False))
    return np.array(vals,float)
if __name__=='__main__':
    keys=list(map(int,sys.argv[2:]))
    for row in rows('test')+rows('dev')+rows('fit'):
        if row['task']!='beat_block_hammer' or (keys and row['episode_index']not in keys):continue
        for name in sys.argv[1].split(','):
            x=record(row,name)
            if x is None:continue
            z=x[:,:3]-np.nanmedian(x[:8,:3],0)
            n=len(x)
            def show(v):
                vis=np.isfinite(v)
                return ('%.1f/%d'%(np.mean(v[vis]),vis.sum())) if vis.any() else '-'
            j=np.arange(n)
            print(row['episode_index'],name,n,*(f'{show(z[s,0])},{show(z[s,2])}'for s in [j<.2*n,(j>.47*n)&(j<.64*n),j>=.65*n]))

