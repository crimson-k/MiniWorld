"""Local screen-space quality cues. Use emitted camera RGB and predicted masks only, never labels."""
import cv2,numpy as np
cv2.setNumThreads(1)
def vec(tile):
    img=tile[:,:,:3]; u=tile[:,:,3].astype('f')/255;whole=np.maximum(tile[:,:,4].astype('f')/255,u)
    arm=tile[:,:,5].astype('f')/255
    fg=((u>.53)*255).astype('uint8')
    allmask=((whole>.53)*255).astype('uint8')
    interior=cv2.erode(fg,np.ones((5,5),'uint8'))
    ring=cv2.dilate(fg,np.ones((5,5),'uint8'))-interior
    a=max(float(whole.sum()),1.);b=max(float(u.sum()),1.)
    feats=[np.log(a),np.log(b),b/a,(u*u).sum()/b,(whole*whole).sum()/a,(arm*whole).sum()/a,(arm*u).sum()/b]
    for m in (fg,allmask):
        x,y,w,h=cv2.boundingRect(m)
        s=cv2.countNonZero(m)
        p=max(1,cv2.countNonZero(cv2.dilate(m,None)-m))
        f=cv2.moments(m,True)
        hu=cv2.HuMoments(f).ravel()[:3]
        feats.extend([np.log1p(s),w/128,h/128,w/(h+1),s/max(w*h,1),p/128,s/p**2,
            f['mu11']/max(s*s,1.),(f['mu20']-f['mu02'])/max(s*s,1.),*hu])
    grey=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    dx=cv2.Sobel(grey,cv2.CV_32F,1,0,ksize=3)/8.
    dy=cv2.Sobel(grey,cv2.CV_32F,0,1,ksize=3)/8.
    grad=cv2.magnitude(dx,dy)
    h0=cv2.absdiff(grey,cv2.GaussianBlur(grey,(3,3),.65))
    h1=cv2.absdiff(grey,cv2.GaussianBlur(grey,(7,7),1.5))
    h2=cv2.absdiff(grey,cv2.GaussianBlur(grey,(13,13),3.1))
    edge=cv2.Canny(grey,25,65,L2gradient=True)
    thin=cv2.dilate(fg,None)-cv2.erode(fg,None)
    feats.extend([cv2.mean(cv2.dilate(edge,None),mask=thin)[0]/255,
                  cv2.mean(cv2.dilate(thin,None),mask=cv2.bitwise_and(edge,ring))[0]/255])
    for m in (interior,ring):
        mu,sd=cv2.meanStdDev(img,mask=m)
        feats.extend([*mu.ravel()/255,*sd.ravel()/255])
        vals=[]
        for z in (grad,h0,h1,h2,edge):
            mu,sd=cv2.meanStdDev(z,mask=m)
            vals.append(mu[0,0]);feats.extend([mu[0,0]/32,sd[0,0]/32])
        feats.extend([vals[1]/(vals[2]+.1),vals[2]/(vals[3]+.1),vals[0]/(vals[3]+.1)])
    return np.asarray(feats,np.float32)

def causal(base,anchor=None,past=None):
    a=base[:1]if anchor is None else anchor
    b=np.vstack((base[:1],base[:-1]))if past is None else past
    return np.concatenate((base,base-a,(base-a)/(np.abs(a)+.15),base-b),axis=1)

def damage(frame,kind,sign):
    # Synthetic controls are derived from the emitted image, never a simulator render.
    out=frame.copy()
    rgb=frame[:,:,:3].copy()
    mask=cv2.GaussianBlur(frame[:,:,3].astype('f')/255.,(5,5),1.)
    if kind==0:change=cv2.GaussianBlur(rgb,(13,13),2.3)
    elif kind==1:
        y,x=np.mgrid[:128,:128].astype('f')
        change=cv2.remap(rgb,x+sign*5.*np.sin(y*.18),y+3.*np.cos(x*.15),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    else:
        # A second copy of the same subject is partially visible beside it.
        W=np.float32([[1,0,23*sign],[0,1,13]])
        change=cv2.warpAffine(rgb,W,(128,128))
        mask=cv2.warpAffine(mask,W,(128,128))*(1-mask*.6)
    out[:,:,:3]=np.rint(rgb.astype('f')+mask[:,:,None]*(change.astype('f')-rgb)).clip(0,255).astype('uint8')
    return out
def predict(seq,quality,faces):
    geo=np.stack([vec(s)for s in seq])
    f=causal(geo)
    return np.c_[quality.predict(f)[1],faces.predict(f)[1]]
