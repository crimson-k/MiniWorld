"""Offline comparison only. No GT pose, GT crop, pose-fit or editing is used to create these videos."""
from rgb_io import *
from appearance_fk import arm_frames
import sys
R=Path(os.environ['job'])/'steer16'/'matched'
ids=[920042,920096,920140,920190,920196,920291]
def proj(p):
    return 358.64218*p[...,:2]/p[...,2:]+[160.,120.]
def points(b,vis,fk,pads):
    h,w=b.shape
    om=(vis>127).astype(np.uint8)
    arm=np.uint8(fk>0)
    dil=lambda a,k:cv2.dilate(a,np.ones((k,k),np.uint8))
    grip=np.zeros((h,w),'uint8')
    for x,y in np.rint(pads).astype(int):
        cv2.circle(grip,(int(x),int(y)),30,1,-1)
    rois=[dil(om,5)*(1-dil(arm,3)),dil(arm,7)*(1-dil(om,5)),grip*dil(arm,7)*(1-dil(om,5))]
    result=[]
    for mask in rois:
        q=cv2.goodFeaturesToTrack(b,120,.012,3,mask=mask,blockSize=3)
        result.append(np.empty((0,2),'f')if q is None else q.reshape(-1,2))
    return result
def track(a,b,regions):
    v=np.concatenate(regions)
    if not len(v):return [None]*3
    def lk(x,y,p):
        return cv2.calcOpticalFlowPyrLK(x,y,p,None,winSize=(13,13),maxLevel=2,criteria=(3,16,.01),minEigThreshold=1e-4)
    p,ok,err=lk(a,b,v)
    q,back,_=lk(b,a,p)
    keep=(ok[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(q-v,axis=1)<1.0)&(err[:,0]<22)
    out=[];i=0
    for x in regions:
        j=i+len(x)
        d=(p-v)[i:j][keep[i:j]]
        out.append(None if len(d)<3 else [float(t) for t in np.median(d,axis=0)]+[float(np.median(np.linalg.norm(d,axis=1))),len(d),len(x)])
        i=j
    return out
def episode(row,method):
    id=str(row['episode_index'])
    out=R/method/(id+'.tracks.json')
    if out.is_file():return
    src=R/'zero'/(id+'.npy')
    target=R/method/(id+'.npy')
    if not target.with_suffix('.mp4').exists() or not src.with_suffix('.view.npz').exists() or not target.with_suffix('.view.npz').exists():return
    a=np.load(src);b=np.load(target)
    ref=np.load(src.with_suffix('.view.npz'));seg=ref['m'][:,0]
    pa=ref['p'];pb=np.load(target.with_suffix('.view.npz'))['p']
    n=len(pa)
    assert len(a)==len(b)==n==len(pb)==length(row)
    pad=proj(arm_frames(row,np.arange(n))[...,:3])
    arms=robot(row,range(n))[...,3]
    readings=[]
    for i in range(n):
        x=cv2.cvtColor(a[i],cv2.COLOR_BGR2GRAY)
        y=cv2.cvtColor(b[i],cv2.COLOR_BGR2GRAY)
        regions=points(x,seg[i],arms[i],pad[i])
        readings.append(track(x,y,regions))
    rec=dict(task=row['task'],id=id,method=method,reference=proj(pa).tolist(),estimate=proj(pb).tolist(),view_cm=(pb*100).tolist(),base_cm=(pa*100).tolist(),tracks=readings,firstmax=int(np.abs(a[0].astype('i2')-b[0]).max()))
    out.write_text(json.dumps(rec,allow_nan=False))
    print('LK',method,id,n)
if __name__=='__main__':
    import time
    start=time.monotonic()
    while True:
        for r in rows('test'):
            if r['episode_index'] in ids:
                for method in ('1R','1L','1P','1N','24R','24L','24P','24N'):episode(r,method)
        if 'watch' not in sys.argv or len(list(R.glob('*/*.tracks.json')))>=48 or time.monotonic()-start>1500:break
        time.sleep(10)

