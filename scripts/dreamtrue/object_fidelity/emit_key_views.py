"""Replay all chronological views of each development trajectory as full native videos.
Only the emitted frame, the observed still and earlier frames can supply colors.
The QA path uses four OLD/NOW likelihoods. The optional discrete choice prompt is not run.
"""
import os,time,sys,json
import numpy as np,cv2
from pathlib import Path as P
from rgb_io import key,pred,length,sha,rows,D
from material_windows import cases,cache,p
from eval_rgb import write
from restore_visible_texture import register,quality
from transfer_material_features import mixture
cv2.setNumThreads(1)
home=cache/'continuous_views_l4'
longest=cache/'continuous_views'
def source_file(row):
    asset=key(row)+'.npz'
    return (longest if length(row)==377 else home)/asset
def rough(sig):
    u=sig.astype('f')/255.
    x=u[:,:,:3];mr=u[:,:,6:9];ref=u[:,:,9:12]
    edge=cv2.dilate(u[:,:,4],np.ones((9,9),'uint8'))-cv2.erode(u[:,:,4],np.ones((9,9),'uint8'))
    mismatch=cv2.blur(np.abs(mr-x).mean(2),(7,7))
    field=mr+((.18+.72*(1-np.exp(-11*mismatch)))*edge)[:,:,None]*(x-mr)
    diff=ref-field
    prs=np.clip(u[:,:,3]*1.25+.15*edge,0,1)[:,:,None]
    return np.rint(np.clip(field+prs*(1.03*diff-.62*cv2.blur(diff,(5,5))+.10*(ref-cv2.blur(ref,(3,3)))),0,1)*255).astype('uint8')
def direction(pair,desc,images,signal):
    view=np.asarray(desc['pose_probs'])
    v=np.sqrt(view[:-1]*view[-1:]).sum(1)
    prompt=np.exp((np.asarray(desc['prompt'])-1.)*90.)
    texture=np.asarray(desc['texture'])
    same=pair[:,:2].sum(1).clip(0,1)
    cov=np.asarray(desc['coverage'])
    confidence=.56*texture+.22*prompt+.12*v+.10*same
    hi=np.array([quality(im,s[:,:,3])for im,s in zip(images[:-1],signal[:-1])])
    score=confidence+.16*(hi+.18*cov[:-1])
    allowed=(cov[:-1]>.28)&(texture>=.70)&(same>.46)
    reliable=(cov[-1]>.28)and(desc['area'][-1]>170)and(view[-1,4]<.46)
    score[~allowed]=-9
    return int(score.argmax()) if reliable and np.max(score)>.67 else -1
def trust():
    with np.load(p/'emitted_predicted_only.npz')as d:
        x=d['scores'];starts=np.unique(d['start'])
        assert len(starts)==len(d['files'])
        m=(x[:,0]>.89)|((x[:,4]>.37)&(x[:,6]>.60)&(x[:,12]>.64))
        m[starts]=True
        return dict(zip(d['files'],np.split(m,starts[1:])))
def export(row,approved):
    name=key(row)
    source=source_file(row)
    data=np.load(source)
    tags=['local','view','parts','recent','safeview']
    targets={k:pred(p/('train_'+k+'4000'),row)for k in tags}
    if all(t.is_file()for t in targets.values()):return
    # No input sequence is reordered, cropped in time or tiled across methods.
    img=data['signal']
    rect=data['rect'];frames=data['whole'];matches=data['matches']
    desc=json.loads(str(data['descriptors']))
    pair=data['pair'];choices=data['indices'];boxes=data['boxes']
    raw=img[:,:,:,:3].copy();raw[0]=data['first']
    assert len(img)==len(frames)==length(row)==len(rect)
    keys=data['keys']if 'keys'in data else np.arange(12,len(img))
    assert len(choices)==len(keys)
    assert np.array_equal(keys[::4] if 'keys' not in data else keys,np.arange(12,len(img),4))
    home.mkdir(exist_ok=True)
    out={tag:frames.copy()for tag in tags}
    selected=[];start=time.monotonic()
    for f in range(1,len(img)):
        ml=rough(img[f])
        versions={tag:ml for tag in tags}
        if f>=12:
            stamp=(f//4)*4
            i=int(np.searchsorted(keys,stamp))
            assert keys[i]==stamp and 0<=f-stamp<=3
            past=choices[i];idx=np.r_[past,f]
            assert np.max(past)<f and past[0]==0
            src=raw[idx];signals=img[idx]
            view_imgs=src.astype('f')/255.;sig=signals.astype('f')/255.
            chosen=direction(pair[i],desc[i],view_imgs,sig)
            # The three first-epoch variants use exactly the same pose confidence.
            # Reuse a learned quality rule only on the previous completed latent (floor to 4 frames).
            allowed=approved[past//4]
            valid=pair[i].copy();valid[~allowed]=0.
            safe=direction(valid,desc[i],view_imgs,sig)
            info={'frame':f,'past':past.tolist(),'chosen':chosen,'safe':safe,'approved':allowed.tolist()}
            restored={}
            for tag,j in [('view',chosen),('recent',3),('safeview',safe)]:
                if j<0:continue
                if j not in restored:
                    warped=register(view_imgs[j],view_imgs[-1],sig[j],sig[-1])
                    restored[j]=np.rint((ml.astype('f')+255.*warped[0]).clip(0,255)).astype('uint8')if warped is not None else ml
                versions[tag]=restored[j]
            refs=dict(MR=signals[-1,:,:,6:9],ML=ml)
            v=mixture(src,signals,np.arange(4),desc[i],matches[i].astype('f'),boxes[np.r_[f,past]],refs)
            versions['parts']=v['dense']
            info['mask_changed']={tag:int(np.any(z!=ml,axis=-1).sum())for tag,z in versions.items()}
            selected.append(info)
        x,y=rect[f]
        for tag,tile in versions.items():out[tag][f,y:y+128,x:x+128]=tile
        if f%100==0:print(name,f,round(time.monotonic()-start,1),flush=True)
    for tag,t in targets.items():
        assert len(out[tag])==length(row)
        write(t,out[tag],0)
        cap=cv2.VideoCapture(str(t))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==len(img) and abs(cap.get(cv2.CAP_PROP_FPS)-30)<.001
        cap.release()
    rec=dict(name=name,source=str(source),frames=len(img),results=selected,
        tracks={k:sha(f)for k,f in targets.items()},script=sha(P(__file__)))
    (home/(name+'_selected.json')).write_text(json.dumps(rec))
    print('written',name,len(img),round(time.monotonic()-start,1))
if __name__=='__main__':
    subset=sorted([r for r in rows('dev')if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    assert len(subset)==8 and all(r['split']=='train'for r in subset)
    approved=trust()
    if sys.argv[1]=='probe':subset=subset[:1]
    for row in subset:
        if sys.argv[1]=='ready' and not source_file(row).is_file():continue
        export(row,approved[key(row)])
