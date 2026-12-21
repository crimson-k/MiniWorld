"""Online subpixel material memory with a trained admission model and trusted older keyframes.
No simulator geometry/texture and no frame later than the query. RGB history is always the
original emitted forecast, never a previously restored image. This prevents positive feedback.
"""
from pathlib import Path as P
import numpy as np,cv2,os,sys,json,time
from material_windows import cases,p,cache,rows,key,pred,length,sha
from appearance_screen import vec,causal
from eval_rgb import write
from rgb_io import read_video
cv2.setNumThreads(1)
root=cache/'continuous_views_l4'
blur=lambda a,t=1.2:cv2.GaussianBlur(a,(0,0),t)
def gray(x):return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
def source(r):return (cache/'continuous_views'if length(r)==377 else root)/(key(r)+'.npz')
def classify(sig):
    # No hidden annotations or file IDs are passed to the classifier.
    feat=causal(np.stack([vec(t) for t in sig]))
    cfg=json.load(open(p/'appearance_guard.json'))
    cut=cfg['results']['genuine']['cut']
    screen=cv2.ml.RTrees_load(str(p/'appearance_guard_quality.xml'))
    return screen.predict(feat)[1].reshape(-1),cut
class Plate:
    def __init__(self,signal,quality,frame,first=None):
        self.frame=frame
        self.q=quality
        self.rgb=(signal[:,:,:3] if first is None else first).astype('f')/255.
        vis=signal[:,:,3].astype('f')/255.
        shape=np.maximum(signal[:,:,4].astype('f')/255.,vis)
        self.vis=vis
        self.shape=shape
        self.occluder=signal[:,:,5].astype('f')/255.
        self.mask=mask=((shape>.47)*255).astype('uint8')
        self.good=cv2.countNonZero(mask)>105 and vis.sum()>60
        self.center=np.array([64.,64.],np.float32);self.angle=0;self.scale=1.
        self.keys=None
        if not self.good:return
        moments=cv2.moments(mask,True)
        m=moments['m00'];self.center=np.asarray([moments['m10']/m,moments['m01']/m],np.float32)
        self.scale=np.sqrt(m)
        self.angle=np.arctan2(2*moments['mu11'],moments['mu20']-moments['mu02'])*.5
        # Gripper pixels cannot supply matched material corners.
        self.open=np.minimum(vis,1.-self.occluder*.85)
        grey=gray(self.rgb)
        texture=np.clip((grey-blur(grey))*1.75+.5,0.,1.)
        view=np.stack([grey,blur(shape,.94),texture],axis=-1)
        self.track=np.rint(view*255.).astype('uint8')
        keys=cv2.goodFeaturesToTrack(self.track[:,:,0],maxCorners=58,qualityLevel=.015,minDistance=3,
          mask=((self.open>.42)*255).astype('uint8'),blockSize=4)
        allpts=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        edge=max(allpts,key=lambda arr:len(arr),default=None)
        if edge is None or len(edge)<20:self.good=False;return
        edge=edge[::max(1,len(edge)//48)]
        self.keys=(np.concatenate([keys,edge])if keys is not None else edge).astype('f')
        self.energy=blur(np.abs(grey-blur(grey,.97)),1.85)
        delta=self.center
        s=16./max(self.scale,12)
        ca,sa=np.cos(self.angle)*s,np.sin(self.angle)*s
        mat=np.asarray([[ca,sa],[-sa,ca]],np.float32)
        h=np.c_[mat,13.-mat@delta]
        self.thumb=cv2.warpAffine(np.dstack((self.rgb,shape,self.open)),h,(26,26))
        self.quality=float((self.open*np.clip(self.energy/.05,0,1)).sum()/self.open.sum().clip(1))
    def distance(self,new):
        a=self.thumb;b=new.thumb
        def score(s):
            confidence=s[:,:,4]*b[:,:,4]
            cover=confidence.sum().clip(1.)
            iou=(np.minimum(s[:,:,3],b[:,:,3]).sum()/np.maximum(s[:,:,3],b[:,:,3]).sum().clip(1.))
            color=(np.abs(s[:,:,:3]-b[:,:,:3]).mean(2)*confidence).sum()/cover
            return float(.55*iou-.94*color+.18*self.q+.23*self.quality+.03*(self.frame==0))
        u=score(a);v=score(a[::-1,::-1])
        return max(u,v),v>u
def prior(a,b,flip):
    delta=b.angle-a.angle+np.pi*flip
    if abs(abs(delta)-np.pi*2)<.22:delta=0.
    sc=np.clip(b.scale/a.scale,.6,1.7)
    ca,sa=np.cos(delta)*sc,np.sin(delta)*sc
    mat=np.asarray([[ca,-sa],[sa,ca]],np.float32)
    return np.c_[mat,b.center-mat@a.center].astype('f')
def correspond(a,b,flip):
    p0=a.keys
    if len(p0)<6:return
    init=prior(a,b,flip)
    start=cv2.transform(p0,init)
    args=dict(winSize=(13,13),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.025),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,er=cv2.calcOpticalFlowPyrLK(a.track,b.track,p0,start.copy(),**args)
    back,ok2,er2=cv2.calcOpticalFlowPyrLK(b.track,a.track,q,p0.copy(),**args)
    use=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back-p0,axis=-1)[:,0]<1.25)&(er[:,0]<27.)
    if use.sum()<7:return
    x=p0[use];y=q[use]
    # Rigid similarity motion prevents merging a partial gripper into the object.
    af,inlier=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.85,
        maxIters=150,confidence=.98,refineIters=10)
    if af is None or inlier.sum()<6:return
    center=af[:,:2]@a.center+af[:,2]
    if np.linalg.norm(center-b.center)>12:return
    support=cv2.warpAffine(a.shape,af,(128,128))
    match=np.minimum(support,b.shape).sum()/np.maximum(support,b.shape).sum().clip(1.)
    if match<.61:return
    tight=np.mean(inlier[:,0])
    # Signed confidence penalizes unsuccessful tracking across a change of face.
    geometric=np.clip((match-.60)/.23,0,1)*np.clip(tight/.78,0,1)
    stack=np.dstack((cv2.warpAffine(a.rgb,af,(128,128),flags=cv2.INTER_CUBIC),cv2.warpAffine(np.dstack([a.open,a.energy]),af,(128,128),flags=cv2.INTER_LINEAR)))
    old=stack[:,:,:3].clip(0,1);seen=stack[:,:,3].clip(0,1)
    valid=seen*b.open
    change=old-b.rgb;low=blur(change,2.)
    err=blur(np.abs(low).mean(2),1.8)
    cover=np.clip(cv2.erode(valid,np.ones((3,3),'uint8'))*1.8-.35,0,1)
    if cover.sum()<60:return
    overlap=np.exp(-err*8.)*cover*geometric
    return old,stack[:,:,4].clip(0.,1.),overlap,geometric,match,af
def resolve(now,bank):
    if not now.good or not len(bank):return now.rgb,None
    options=sorted([(*plate.distance(now),i)for i,plate in enumerate(bank)],reverse=True)
    choices={i:flip for _,flip,i in options[:3]}
    for i in [0,len(bank)-1]:
        if i not in choices:choices[i]=bank[i].distance(now)[1]
    color=now.rgb.copy()
    reliability=.38*np.clip(now.q/.80,0,1)+.37*np.clip(now.energy/.056,0,1)
    details=[]
    for i,flip in choices.items():
        past=bank[i]
        item=correspond(past,now,flip)
        if item is None:continue
        old,en,valid,geom,match,af=item
        agree=valid/(blur(valid,3.)+.08)
        weight=valid*(.63*past.q+.58*np.clip(en/.050,0,1))*(1.18 if past.frame==0 else 1.)
        gain=np.clip((weight-.85*reliability)*2.6,0.,1.)
        detail=old-blur(old,1.55)
        current=now.rgb-blur(now.rgb,1.55)
        residual=detail-current
        # Use prior color at higher support only. Limit changes wherever either view is occluded.
        proposal=now.rgb+residual+blur(old-now.rgb,1.55)*.28
        # Pixel-wise robust selection. Preserve the best view instead of averaging glints.
        select=blur(gain*np.clip(agree,0.,1.),.9)
        target=(now.rgb+(proposal-now.rgb)*select[:,:,None]).clip(0.,1.)
        color=np.where((weight>=reliability)[:,:,None],target,color)
        reliability=np.maximum(reliability,weight)
        details.append([past.frame,round(float(select.mean()),6),round(float(match),4)])
    return color,details
def render(r,short=False):
    uid=key(r)
    path=source(r)
    dest=pred(p/'train_burst4000',r)
    control=pred(p/'train_plain4000',r)
    if dest.is_file()and control.is_file():return
    # Input is strictly this run's saved causal, generated MP4. Verify its camera-track
    # hash against the manifest written by the previous output-only process.
    generated=pred(p/'train_local4000',r)
    assert generated.resolve().is_relative_to((p/'train_local4000'/'pred').resolve())
    receipt=root/(uid+'_selected.json')
    if not generated.is_file()or not receipt.is_file():return
    assert sha(generated)==json.loads(receipt.read_text())['tracks']['local']
    forecast=read_video(generated,range(length(r)))
    assert r['split']=='train'
    # Only masks predicted by the camera reader are permitted from the VLM cache.
    with np.load(path)as d:
        masks=d['signal'][:,:,:,3:6]
        rect=d['rect']
    assert len(forecast)==length(r)==len(masks)
    colors=np.stack([im[v:v+128,u:u+128]for im,(u,v)in zip(forecast,rect)])
    sig=np.concatenate([colors,masks],axis=-1)
    first=colors[0]
    # An identically re-encoded local video controls for this additional H.264 pass.
    scores,cut=classify(sig)
    bank=[Plate(sig[0],1.,0,first)]
    if not bank[0].good:bank=[]
    out=forecast.copy()
    report=[]
    cv2.setRNGSeed(7)
    for j in range(1,len(sig)):
        current=Plate(sig[j],float(scores[j]),j)
        recovered,details=resolve(current,bank)
        u,v=rect[j]
        pixels=np.rint(recovered*255).astype('uint8')
        orig=out[j,v:v+128,u:u+128]
        changed=np.abs(orig.astype('i')-pixels.astype('i'))
        orig[:]=pixels
        write_flag=current.good and scores[j]>=cut
        if write_flag:
            # Keep recent views and a long-lived clear anchor. Never recycle a synthesized output.
            bank.append(current)
            if len(bank)>13:
                recent=bank[-5:];older=bank[1:-5]
                # Remove a redundant old pose if the bank is full, preserving unusual views.
                merit=[x.q+.34*x.quality-.42*max(x.distance(y)[0]for y in bank if x.frame!=y.frame)for x in older]
                bank=[bank[0]]+[x for j0,x in enumerate(older)if j0!=np.argmin(merit)]+recent
        if details:assert all(t[0]<j for t in details)
        report.append(dict(f=j,wrote=bool(write_flag),quality=float(scores[j]),used=details,change=int(changed.max())))
    if short:
        check,_=classify(sig[:57])
        assert np.array_equal(check,scores[:57])
        print('quality-prefix matched')
    write(control,forecast,0)
    write(dest,out,0)
    rec=dict(id=uid,trace=report,sha=sha(dest),cut=cut)
    (root/(uid+'_burst.json')).write_text(json.dumps(rec))
    print('emitted',uid,len(report)+1,'writes',sum(int(t['wrote'])for t in report),'used',sum(bool(t['used'])for t in report),
          'change_gt5',sum(t['change']>5 for t in report))
if __name__=='__main__':
    mode=sys.argv[1];st=time.monotonic()
    selected=sorted([r for r in rows('dev')if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    if mode=='probe':selected=selected[:1]
    for r in selected:
        if mode=='ready' and not source(r).is_file():continue
        render(r,mode=='probe')
    print('seconds',round(time.monotonic()-st,1))
