"""Prefer reliable *areas*, allowing a clean subset of a damaged frame to update the result.
Both candidates share the same C output, ShortMemory, VLM patch maps and spatial reader.
The first-only control explicitly disables the remaining choices in this final retrieval.
"""
import cv2,numpy as np
import json,time,sys,torch
from material_windows import p,rows,cases
from emit_key_views import source_file,rough
from transfer_material_features import register,confidence,warp_old,blur,magnitude
from regional_reliability import predict,loader
from rgb_io import key,length,pred,sha
from eval_rgb import write
cv2.setNumThreads(1)
def update(img,f,refs,mask,desc,cross,boxes,prob):
    # The current field is not a source. The first four elements are all historical.
    q=img.astype('f')/255.
    base=f.astype('f')/255.
    sig=mask.astype('f')/255.
    x=q[-1];seen=cv2.erode(sig[-1,:,:,3],np.ones((3,3),'uint8'))
    needed=blur(magnitude(base),2.3)
    out=[f,f];coverage=desc['coverage']
    if coverage[-1]<.28:return out,[0.,0.,0.]
    stats=[];scores=[];deltas=[];origin=[]
    for j in range(4):
        if coverage[j]<.25:continue
        info=register(q[j],x,sig[j],sig[-1])
        if info is None:continue
        surface,alpha,pix,uv,length=warp_old(q[j],sig[j],x,info)
        aligned=confidence(cross[:,j],boxes[0],boxes[j+1],pix,uv)
        gate=((seen-.32)*2.2).clip(0,1)*((alpha-.24)*2.1).clip(0,1)
        mismatch=blur(np.abs(blur(x)-blur(surface)).mean(2),1.8)
        support=np.exp(-mismatch*6.4)*np.exp(-np.maximum(length-3.,0.)*.21)*gate
        contrast=blur(magnitude(surface),2.3)
        ratio=(contrast+.003)/(needed+.003)
        utility=((ratio-.84)*1.45).clip(0,1)
        strength=(.2+.8*utility)*support
        visibility=np.clip((desc['texture'][j]-.38)*2.,0,1)
        # Select reliable detail pixel by pixel instead of discarding an entire
        # partially occluded view. Visible historical support remains mandatory.
        old=cv2.remap(prob[j],*uv,cv2.INTER_LINEAR)
        write=np.clip((old-.31)/.36,0.,1.)
        gain=np.clip(1.+2.7*(old-prob[-1]),.20,1.8)
        score=strength*aligned*(.26+.74*visibility)*write*gain
        origin.append(j)
        scores.append(score)
        delta=surface-base
        deltas.append(delta-.81*blur(delta,1.5))
    if not len(scores):return out,[0.,0.,0.]
    field=np.clip(1.43*np.stack(scores),0.,1.)
    delta=np.stack(deltas)
    importance=np.exp(field*8.)-1.
    def fuse(lim):
        w=importance*lim[:,None,None]
        weights=w/(w.sum(0,keepdims=True)+.15)
        y=base+((delta*weights[:,:,:,None]).sum(0))*(field*lim[:,None,None]).max(0)[:,:,None]
        return np.rint(255.*y.clip(0,1)).astype('uint8')
    keyframes=np.array(origin)
    a=fuse(np.ones(len(origin),'f'))
    b=fuse((keyframes==0).astype('f'))
    measure=[int((abs(a.astype('f')-b).max(-1)>2).sum()),int((field.max(0)>.2).sum()),int((seen>.4).sum())]
    return [a,b],measure
def process(row,detector,dry):
    names=['regional','regionalfirst']
    dest={k:pred(p/('train_'+k+'4000'),row)for k in names}
    if all(t.is_file()for t in dest.values()):return
    with np.load(source_file(row),allow_pickle=False)as a:
        frames=a['whole'];img=a['signal'];rect=a['rect'];first=a['first']
        match=a['matches'];boxes=a['boxes'];keys=a['keys']if 'keys'in a else np.arange(12,len(img))
        past=a['indices'];desc=json.loads(str(a['descriptors']))
    assert len(img)==length(row)==len(frames)
    raw=img[:,:,:,:3].copy();raw[0]=first
    prob=predict(detector,img,True)
    if dry:
        prefix=predict(detector,img[:43],True)
        assert np.max(np.abs(prob[:43]-prefix))<3e-5
    output={k:frames.copy()for k in names}
    event=[]
    for f in range(1,len(frames)):
        base=rough(img[f]);panel=[base,base]
        if f>=12:
            mark=f//4*4
            i=int(np.searchsorted(keys,mark))
            assert mark==keys[i]and max(past[i])<mark<=f
            idx=np.r_[past[i],f]
            panel,counts=update(raw[idx],base,past[i],img[idx],desc[i],match[i].astype('f'),boxes[np.r_[f,past[i]]],prob[idx])
            event.append(counts)
        u,v=rect[f]
        for name,rgb in zip(names,panel):
            output[name][f,v:v+128,u:u+128]=rgb
    for k in names:write(dest[k],output[k],0)
    counts=np.sum(event,axis=0)
    print(key(row),len(frames),counts.tolist(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    dry=sys.argv[1]=='probe'
    model=loader()
    clips=sorted([r for r in rows('dev')if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    assert len(clips)==8 and all(r['split']=='train'for r in clips)
    if dry:clips=clips[:1]
    for r in clips:process(r,model,dry)
