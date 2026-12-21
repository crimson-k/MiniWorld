"""Memory keys are selected independently at every visible surface point.
Only generated history or the observed first view may supply a color.
"""
from restore_visible_texture import np,cv2,blur,magnitude,register

def directions(x,y,box):
    left,top,side=box
    col=((x-left+.5)/side*12.-.5).clip(0,10.9999)
    row=((y-top+.5)/side*12.-.5).clip(0,10.9999)
    j=row.astype('i');i=col.astype('i')
    fy=row-j;fx=col-i
    ids=i+12*j
    return [(ids,(1-fx)*(1-fy)),(ids+1,fx*(1-fy)),(ids+12,(1-fx)*fy),(ids+13,fx*fy)]

def confidence(cross,from_box,to_box,pixel,old):
    # Two-level temporal cross affinity. A valid local match must be strong in
    # absolute terms *and* distinguishable from unrelated parts of the object.
    values=cross.mean(0)
    mu=values.mean(1,keepdims=True);sd=values.std(1,keepdims=True)
    prob=np.clip((values-.38)/.36,0,1)*np.clip(.55*(values-mu)/(.025+sd)+.34,0.,1.)
    hit=np.zeros_like(pixel[0])
    for i,w in directions(*pixel,from_box):
        for j,t in directions(*old,to_box):
            hit+=prob[i,j]*w*t
    return blur(hit,1.1)

def warp_old(old,sig,dst,info):
    # Determine only a small correction to the image registration from apparent
    # geometric misalignment. No coordinate is projected into another time step.
    h=info[3]
    visible=sig[:,:,3]
    affine=cv2.warpAffine(old,h,(128,128),flags=cv2.INTER_CUBIC).clip(0,1)
    def luma(x):return cv2.cvtColor(np.rint(x*255).astype('uint8'),cv2.COLOR_BGR2GRAY)
    shift=cv2.calcOpticalFlowFarneback(luma(dst),luma(affine),None,.5,2,11,3,5,1.15,0)
    delta=blur(shift,1.15)
    length=np.linalg.norm(delta,axis=2)
    delta*=np.minimum(1.,3.2/(.001+length))[:,:,None]
    y,x=np.mgrid[:128,:128].astype('f')
    u=x+delta[:,:,0];v=y+delta[:,:,1]
    inv=cv2.invertAffineTransform(h)
    px=inv[0,0]*u+inv[0,1]*v+inv[0,2]
    py=inv[1,0]*u+inv[1,1]*v+inv[1,2]
    re=cv2.remap(old,px,py,cv2.INTER_CUBIC).clip(0,1)
    alpha=cv2.remap(visible,px,py,cv2.INTER_LINEAR)
    area=cv2.erode(alpha,np.ones((3,3),'uint8'))
    return re,area,(x,y),(px,py),length

def mixture(raw,sig,index,pose,cross,boxes,images):
    assert len(raw)==len(sig)and len(index)==4 and max(index)<len(raw)-1
    seq=raw.astype('f')/255.
    masks=sig.astype('f')/255.
    x=seq[-1]
    mr=images['MR'].astype('f')/255.
    ml=images['ML'].astype('f')/255.
    now=masks[-1]
    seen=cv2.erode(now[:,:,3],np.ones((3,3),'uint8'))
    coverage=pose['coverage']
    scores=[];updates=[];plain=[];hit=[];valid=[]
    if coverage[-1]>=.28:
        for k,i in enumerate(index):
            if coverage[k]<.25:continue
            info=register(seq[i],x,masks[i],now)
            if info is None:continue
            surface,alpha,pix,uv,length=warp_old(seq[i],masks[i],x,info)
            aligned=confidence(cross[:,k],boxes[0],boxes[k+1],pix,uv)
            # Close match after registration, excluding unsupported arm pixels.
            gate=np.clip((seen-.32)*2.2,0,1)*np.clip((alpha-.24)*2.1,0,1)
            mismatch=blur(np.abs(blur(x)-blur(surface)).mean(2),1.8)
            error=np.exp(-mismatch*6.4)*np.exp(-np.maximum(length-3.,0.)*.21)
            support=error*gate
            # A localized rather than whole-frame sharpness decision.
            contrast=blur(magnitude(surface),2.3)
            needed=blur(magnitude(ml),2.3)
            ratio=(contrast+.003)/(needed+.003)
            utility=np.clip((ratio-.84)*1.45,0,1)
            strength=(.20+.8*utility)*support
            angular=pose['texture'][k]
            visibility=np.clip((angular-.38)*2.,.0,1.)
            likelihood=aligned*(.26+.74*visibility)
            scores.append(strength*likelihood)
            plain.append(strength)
            hit.append(aligned)
            valid.append(k)
            updates.append(surface-ml)
    def output(w,with_prior):
        if not len(w):return np.zeros_like(ml),np.zeros_like(ml),np.zeros_like(ml)
        w=np.stack(w)
        if with_prior:w=np.clip(1.43*w,0,1)
        weights=(np.exp(w*8.)-1)
        weights=weights/(np.sum(weights,0,keepdims=True)+.15)
        delta=np.stack(updates)
        low=np.stack([blur(z,1.5)for z in delta])
        detail=((delta-.81*low)*weights[:,:,:,None]).sum(0)
        colors=(delta*weights[:,:,:,None]).sum(0)
        coverage=np.maximum.reduce(w)[:,:,None]
        used=np.zeros((128,128,3),'f')
        for v,k in enumerate(valid):
            used+=weights[v,:,:,None]*np.array([[.3,.8,.9],[.3,.85,.3],[.94,.36,.77],[.08,.56,.97]],'f')[k]
        return coverage*detail,coverage*colors,used*coverage
    d,c,m=output(scores,True)
    neutral,_,_=output(plain,False)
    result=dict(neutral=ml+neutral,dense=ml+d,strong=ml+1.78*d,material=ml+.62*c+.38*d,memory_source=m)
    return {k:np.rint(255.*v.clip(0.,1.)).astype('uint8')for k,v in result.items()}
