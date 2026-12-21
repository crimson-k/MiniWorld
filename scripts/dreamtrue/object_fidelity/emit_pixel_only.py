"""Negative control for the 2-level VLM matcher. No VLM descriptor enters this process.
Use the exact same historical camera crops, registrations and mixture strength. Set the
VLM match terms to their neutral multiplicative value (one) for all visible source points.
"""
from emit_key_views import source_file,rough
import transfer_material_features as transfer
from eval_rgb import write
from material_windows import p,rows,cases
from rgb_io import key,length,pred,sha
import json,numpy as np,sys,time,cv2
cv2.setNumThreads(1)
def no_vlm(cross,from_box,to_box,pixel,old):
    return np.ones_like(pixel[0])
transfer.confidence=no_vlm
def registered(f):
    times=[0,4*round(.42*f/4),4*round(.74*f/4),f-8]
    if times!=sorted(set(times)):times=[0,round((f-8)/3),round((f-8)*2/3),f-8]
    assert len(set(times))==4 and min(times)==0 and max(times)<f
    return times
def process(row):
    target=pred(p/'train_pixel4000',row)
    if target.is_file():return
    with np.load(source_file(row),allow_pickle=False)as a:
        frames=a['whole'];img=a['signal'];rect=a['rect'];first=a['first']
    assert len(img)==length(row)==len(frames)
    raw=img[:,:,:,:3].copy();raw[0]=first
    occ=img[:,:,:,3].astype('f')/255.
    allpix=np.maximum(occ,img[:,:,:,4].astype('f')/255.)
    coverage=occ.sum((1,2))/np.maximum(1.,allpix.sum((1,2)))
    for f in range(1,len(frames)):
        texture=rough(img[f])
        if f>=12:
            mark=f//4*4
            earlier=registered(mark)
            ids=earlier+[f]
            meta=dict(texture=[1.]*4,coverage=coverage[earlier+[mark]])
            refs=dict(MR=img[f,:,:,6:9],ML=texture)
            out=transfer.mixture(raw[ids],img[ids],np.arange(4),meta,np.zeros((1,4)),[None]*5,refs)
            texture=out['dense']
        x,y=rect[f]
        frames[f,y:y+128,x:x+128]=texture
    write(target,frames,0)
    print(key(row),len(frames),sha(target)[:12],flush=True)
if __name__=='__main__':
    shots=sorted([r for r in rows('dev')if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    assert len(shots)==8 and all(r['split']=='train'for r in shots)
    if sys.argv[1]=='probe':shots=shots[:1]
    for r in shots:process(r)
