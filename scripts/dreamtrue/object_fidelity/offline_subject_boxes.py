"""Target crops for offline diagnostics on sealed videos. No model inference.
The robot's actions, object identities and simulator artwork are not used.
"""
import numpy as np,cv2
from common import D, S, key, nframes

def frame_boxes(r,verify=False):
    n=nframes(r)
    with np.load(D/r['reward'],allow_pickle=False) as a:
        xyz=a['object_pose'][:n,0,:3].astype(float)
        K,E=a['K'],a['E']
        valid=a['object_pixels'][:n,0]>=128
    p=(xyz@E[:3,:3].T+E[:3,3])@K.T
    assert np.all(p[:,2]>0) and len(valid)==n
    screen=p[:,:2]/p[:,2:]
    if r['split']=='test':
        with np.load(S/'test_metrics'/(key(r)+'.npz')) as a:masks=a['full']
    else:
        with np.load(S/'gt'/(key(r)+'.npz'))as a:masks=a['x'][...,8].copy()
    points=np.arange(0,n,4)
    assert len(points)==len(masks)
    box=np.array([cv2.boundingRect(m)for m in masks],float)
    box[:,:2]+=box[:,2:]*.5
    box[:,:2]-=screen[points]
    ok=np.all(box[:,2:]>0,1)
    assert ok.sum()>=2
    def aligned(which):
        cx,cy,bw,bh=np.stack([np.interp(np.arange(n),points[which],v[which]) for v in box.T])
        # Use actual projected motion every frame; interpolate only the box size and
        # the projected silhouette-center offset relative to the object origin.
        bins=np.ceil(np.maximum(bw/4,bh/3)*1.20).clip(2,80).astype(int)
        w=bins*4;h=bins*3
        x=np.rint(screen[:,0]+cx-w*.5).clip(0,320-w)
        y=np.rint(screen[:,1]+cy-h*.5).clip(0,240-h)
        return np.stack((x,y,w,h),1).astype(np.int32)
    crops=aligned(ok)
    assert ((crops[:,:2]>=0)&(crops[:,:2]+crops[:,2:]<=[320,240])).all()
    assert valid.sum()>0 and np.any(valid[1:]&valid[:-1])
    if not verify:return crops,valid
    def coverage(c,ids):
        scores=[]
        for i in ids:
            f=points[i]
            if not (ok[i] and valid[f]):continue
            x,y,w,h=c[f]
            scores.append(cv2.countNonZero(masks[i,y:y+h,x:x+w])/cv2.countNonZero(masks[i]))
        return scores
    seen=coverage(crops,np.arange(len(points)))
    withheld=[]
    for k in (0,1):
        sel=np.arange(len(points))%2==k
        if (ok&~sel).sum()>1:withheld+=coverage(aligned(ok&~sel),np.where(sel)[0])
    return crops,valid,seen,withheld
