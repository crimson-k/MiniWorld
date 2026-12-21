"""Post-hoc visual checks. A center estimated from the true visible object is used for viewing only."""
from measure_objects import *
from pathlib import Path
examples={920143:164,920245:147,920043:128,920099:140,920192:106,920297:203}
def center(real,h=116,w=156):
    x,y,ww,hh=cv2.boundingRect(real)
    cx,cy=((x+ww//2),(y+hh//2)) if ww*hh else (160,120)
    return np.clip(cy-h//2,0,240-h),np.clip(cx-w//2,0,320-w)
def episode_masks(r):
    if r["split"]=="train":
        data=np.load(S/'gt'/(key(r)+'.npz'))['x']
        return data[:,:,:,7],data[:,:,:,8]
    with np.load(S/'test_metrics'/(key(r)+'.npz')) as d:return d['vis'],d['full']
def focus(vis,full,mode):
    n=vis.shape[0]
    a=(vis>0).sum((1,2))
    c=1-a/np.maximum((full>0).sum((1,2)),1)
    valid=(a>=128)&(np.arange(n)>3)
    if mode=='occlusion':merit=np.minimum(c,.47)-.25*np.maximum(c-.5,0.)
    elif mode=='move':
        xy=np.array([center(v,2,2) for v in full])
        change=np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
        merit=np.sqrt(a)*np.clip(change,0,12)*(1-c)
    else:merit=(1-c)*np.sqrt(a)
    merit[~valid]=-1
    return int(np.argmax(merit))
def sheet(rows,groups,path,mode='occlusion',width=144,height=94,scale=2):
    white=(240,241,246);bg=(45,30,19);locs=list(groups)
    out=np.full((32+(height*scale+24)*len(rows),len(groups)*width*scale,3),bg,np.uint8)
    for j,label in enumerate(locs):cv2.putText(out,label,(j*width*scale+6,23),0,.54,white,1,cv2.LINE_AA)
    for i,r in enumerate(rows):
        a,b=episode_masks(r)
        ix=focus(a,b,mode)
        f=ix*4
        if mode=='fixed':f=examples[int(r['source_episode_index'])]-1;ix=round(f/4)
        sy,sx=center(b[ix],height,width)
        y=32+(height*scale+24)*i
        for j,label in enumerate(locs):
            p=D/r['video'] if label=='GT' else pred(groups[label],r)
            if not p.exists():continue
            g=bgr(p,[f])[0]
            u=g[sy:sy+height,sx:sx+width]
            x=j*width*scale
            out[y:y+height*scale,x:x+width*scale]=cv2.resize(u,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            cv2.line(out,(x,y),(x,y+height*scale),bg,1)
        cv2.putText(out,key(r)+'  |  frame '+str(f+1),(6,y+height*scale+17),0,.48,white,1,cv2.LINE_AA)
    cv2.imwrite(str(path),out)
