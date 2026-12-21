"""View-aware texture memory. The VLM only sees the anchor and a prefix of C.
The geometric refinement operates on silhouettes estimated from these same images.
Transfer is restricted to co-visible detail. No patch is read outside this episode.
"""
import numpy as np
import cv2
cv2.setNumThreads(1)

def blur(x,s=1.18):
    return cv2.GaussianBlur(x,(0,0),s)

def magnitude(image):
    high=image-blur(image)
    return np.mean(np.abs(high),2)

def quality(x,m):
    inside=cv2.erode(m,np.ones((5,5),'uint8'))
    e=magnitude(x)
    avg=(e*inside).sum()/max(1.,inside.sum())
    return float(np.clip(np.sqrt(avg/.052),.08,1.))

def score_view(item,values,photos,signal,indices):
    view=np.asarray(values['pose_probs'])
    v=np.sqrt(view[:-1]*view[-1:]).sum(1)
    prompt=np.exp((np.asarray(values['prompt'])-1.)*90.)
    texture=np.asarray(values['texture'])
    pose=np.asarray(item['pose'])
    same=(pose[:,:2].sum(1)).clip(0,1)
    cov=np.asarray(values['coverage'])
    # The calibrated prompt and cropped image descriptors are separate from
    # the direct multiple-choice vote, which may favor the clearest anchor.
    confidence=.56*texture+.22*prompt+.12*v+.10*same
    hi=np.array([quality(photos[i],signal[i,:,:,3])for i in indices])
    q=hi+.18*cov[:-1]
    score=confidence+.16*q
    allowed=(cov[:-1]>.28)&(texture>=.70)&(same>.46)
    reliable=(cov[-1]>.28)and(values['area'][-1]>170)and(view[-1,4]<.46)
    score[~allowed]=-9
    pick=int(score.argmax()) if reliable and np.max(score)>.67 else -1
    votes=np.asarray(item['votes'])[:,:5].mean(0)
    return {'latest':3,'best':int(q.argmax()),'question':int(votes.argmax())if votes.argmax()!=4 else -1,
            'code':int(texture.argmax()),'view':pick}, dict(coverage=cov.tolist(),quality=q.tolist(),score=score.tolist(),
            face=v.tolist(),similarity=texture.tolist(),votes=votes.tolist())

def basis(mask):
    a=mask**2
    y,x=np.mgrid[:128,:128]
    p=np.stack((x,y),-1).reshape(-1,2)
    m=a.reshape(-1);m=m/max(.01,float(m.sum()))
    center=m@p
    centered=p-center
    d,u=np.linalg.eigh((centered.T*m)@centered)
    if np.linalg.det(u)<0:u[:,0]*=-1
    return center,np.sqrt(np.maximum(d,4.)),u

def register(old,x,prev_mask,now_mask):
    s=prev_mask[:,:,3];t=now_mask[:,:,3]
    a=np.maximum(s,prev_mask[:,:,4]);b=np.maximum(t,now_mask[:,:,4])
    c0,r0,u0=basis(a)
    c1,r1,u1=basis(b)
    sx=r1/r0
    scale=np.clip(np.sqrt(np.prod(sx)),.55,1.78)
    if np.any(sx>2.35) or np.any(sx<.4):return None
    tpl=np.concatenate((old,s[:,:,None],a[:,:,None]),2)
    def warp(h):return cv2.warpAffine(tpl,h,(128,128),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    def score(h):
        w=warp(h)
        intersection=np.minimum(w[:,:,4],b).sum()/max(1.,np.maximum(w[:,:,4],b).sum())
        shared=w[:,:,3]*t
        overlap=shared.sum()/max(1.,t.sum())
        err=(np.abs(w[:,:,:3]-x).mean(2)*shared).sum()/max(1.,shared.sum())
        return float(.57*intersection+.27*overlap-.86*err),float(intersection),float(overlap),float(err)
    def solution(linear):
        h=np.c_[linear,c1-linear@c0].astype('f')
        return score(h),h
    choice=[]
    axes=u1@np.diag(sx.clip(.58,1.7))@u0.T
    for offset in [0.,-.18,.18]:
        cc,ss=np.cos(offset),np.sin(offset);b2=np.array([[cc,-ss],[ss,cc]])
        for m in [axes,-axes,np.eye(2)*scale]:
            choice.append(solution(b2@m))
    s0,h=max(choice,key=lambda z:z[0][0])
    # Bounded, photometric 2-D translation search after matching principal axes.
    # These offsets compensate for noisy segmentation centroids, not GT motion.
    for stride in (2.,.65):
        candidate=[]
        for x0 in (-stride,0.,stride):
            for y0 in (-stride,0.,stride):
                hh=h.copy();hh[:,2]+=(x0,y0)
                candidate.append((score(hh),hh))
        s0,h=max(candidate,key=lambda z:z[0][0])
    u=warp(h)
    a,b,c,d=s0
    if b<.55 or c<.24 or d>.19:return None
    measured=np.clip((b-.46)*2.5,0,1)*np.clip((c-.20)*2.4,0,1)
    vis=np.clip((u[:,:,3]-.24)*2.,0,1)*np.clip((t-.28)*2.,0,1)
    # Current gripper / background cannot become an old object's texture.
    shared=cv2.erode(vis,np.ones((3,3),'uint8'))
    patch=u[:,:,:3]
    if shared.sum()<36:return None
    delta=patch-x
    low=blur(delta)
    compatible=np.exp(-blur(np.abs(low).mean(2),1.6)*5.3)
    src=blur(magnitude(patch),1.65);dst=blur(magnitude(x),1.65)
    gain=np.clip((src+.004)/(dst+.004)-.72,0.,1.)
    rel=shared*compatible*gain*measured
    # Transfer high-frequency signal and a limited amount of adjacent chroma.
    update=rel[:,:,None]*(delta-.76*low)
    if rel.sum()<8:return None
    return update,rel,patch,h,s0

def enhance(row,emb,raw,sig):
    n=len(raw)-1
    indices=[i//4 for i in row['frames']]
    assert all(0<=i<n for i in indices)
    assert row['frames']==emb['frames']and row['query']==n*4==emb['query']
    images=raw.astype('f')/255.
    mask=sig.astype('f')/255.
    picks,meta=score_view(row,emb,images,mask,indices)
    # Matching only uses the generated-now image. The texture recipient is the
    # pre-existing MR prediction. A second ablation applies it to ML instead.
    x=images[-1]
    mr=mask[-1,:,:,6:9]
    ref=mask[-1,:,:,9:12]
    low=mr
    edge=cv2.dilate(mask[-1,:,:,4],np.ones((9,9),'uint8'))-cv2.erode(mask[-1,:,:,4],np.ones((9,9),'uint8'))
    mismatch=cv2.blur(np.abs(mr-x).mean(2),(7,7))
    field=mr+((.18+.72*(1-np.exp(-11*mismatch)))*edge)[:,:,None]*(x-mr)
    diff=ref-field
    prs=np.clip(mask[-1,:,:,3]*1.25+.15*edge,0,1)[:,:,None]
    ml=(field+prs*(1.03*diff-.62*cv2.blur(diff,(5,5))+.10*(ref-cv2.blur(ref,(3,3))))).clip(0,1)
    pred={'C':x,'MR':mr,'ML':ml}
    registrations={};choice={}
    for tag,k in picks.items():
        if k>=0 and k not in registrations:
            i=indices[k]
            registrations[k]=register(images[i],x,mask[i],mask[-1])
        z=registrations.get(k)
        shift=0. if z is None else z[0]
        pred[tag]=(ml+shift).clip(0,1)
        choice[tag]=dict(index=k,frame=indices[k]*4 if k>=0 else None,
           active=z is not None,area=float((z[1]>.1).sum())if z is not None else 0.,
           geometry=list(z[4])if z is not None else None)
        if tag=='view':
            pred['visible']=(mr+shift).clip(0,1)
            pred['selected']=images[indices[k]]if k>=0 else np.zeros_like(x)
            pred['mask']=np.repeat(z[1][:,:,None],3,2) if z is not None else np.zeros_like(x)
    return {k:np.rint(v*255.).astype('uint8')for k,v in pred.items()},choice,meta
