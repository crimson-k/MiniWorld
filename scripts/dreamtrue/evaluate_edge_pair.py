"""Measure RGB edge disagreement, matching by integer translations only.
GT is used here for evaluation and never fed to the sampler."""
import sys, cv2, numpy as np, os, json
from pathlib import Path as P
cv2.setNumThreads(1)
root=P(os.environ['trial'])
data=P(os.environ['data'])
out=P(os.environ['out'])
rows=list(map(json.loads,(data/'metadata_test.jsonl').read_text().splitlines()))
EPS=[(920143,164,'Cards'),(920245,147,'Bin'),(920043,128,'Can'),(920099,140,'Cup'),(920192,106,'Hammer'),(920297,203,'Shoe')]
def crop(img,x,y):
    return img[np.arange(y-48,y+48).clip(0,239)[:,None],np.arange(x-48,x+48).clip(0,319)]
def edges(img):
    a=img.astype('float32')/127.5-1
    return np.concatenate([cv2.Sobel(a,-1,i,1-i,ksize=3,scale=.125) for i in (1,0)],axis=2)
def align(a,b,weight):
    # slope vectors, normalized cross-correlation, same signed gradients as the training loss
    gt=edges(a)[18:79,18:79]
    pred=edges(b)
    w=weight.astype('float32')
    x=cv2.matchTemplate(pred,gt*w[:,:,None],cv2.TM_CCORR)[1:34,1:34]
    y=cv2.matchTemplate((pred**2).sum(2),w,cv2.TM_CCORR)[1:34,1:34]
    z=((gt**2).sum(2)*w).sum()
    corr=x/np.sqrt(y.clip(1e-8)*max(z,1e-8))
    dy,dx=np.unravel_index(corr.argmax(),corr.shape)
    err=(np.abs(pred[1+dy:62+dy,1+dx:62+dx]-gt).mean(2)*w).sum()/max(w.sum(),1e-6)
    return [float(err),float(corr.max()),int(dx-16),int(dy-16)]
def evaluate(ep,show,task_label,mapping):
    r=next(a for a in rows if a['source_episode_index']==ep)
    task=r['task']
    pred={k:p/f'pred/{task}/episode{ep}.mp4' for k,p in mapping.items()}
    caps=[cv2.VideoCapture(str(p)) for p in [data/r['video'],*pred.values()]]
    count=(r['raw_length']-1)//4*4+1
    arm=np.load(P(os.environ['dc'])/'frames_fk'/f'{task}__{ep}.npy',mmap_mode='r')
    with np.load(data/r['reward']) as a:
        xyz=a['object_pose'][:,0,:3];E=a['E'];K=a['K'];px=a['object_pixels'][:,0]
    cam=(xyz@E[:,:3].T+E[:,3])@K.T
    uv=cam[:,:2]/cam[:,2:]
    vals=[];tile=None
    for i in range(count):
        frames=[c.read()[1] for c in caps]
        if any(m is None for m in frames):raise ValueError([ep,i])
        u,v=uv[i]
        if i==show-1:
            x0,y0=np.clip(np.rint([u,v]).astype(int)-72,[0,0],[320-144,240-144])
            parts=[]
            for img in frames:
                parts.append(cv2.resize(img[y0:y0+144,x0:x0+144],(220,220),interpolation=cv2.INTER_CUBIC))
            tile=np.full((231,len(frames)*228+130,3),(30,24,18),np.uint8)
            for j,part in enumerate(parts):tile[4:224,130+j*228:350+j*228]=part
            for j,txt in enumerate([task_label,str(ep),'f '+str(i+1)]):
                cv2.putText(tile,txt,(14,80+30*j),0,.64,(225,225,221),1,cv2.LINE_AA)
        if i<1 or px[i]<px[0]*.25 or px[i]<=0 or not(0<=u<320 and 0<=v<240 and cam[i,2]>0):continue
        x,y=np.rint(uv[i]).astype(int)
        imgs=[crop(f,x,y) for f in frames]
        robot=cv2.dilate((crop(arm[i,:,:,3],x,y)>0).astype('uint8'),np.ones((3,3),np.uint8))[18:79,18:79]
        d=np.arange(-30,31)
        keep=(robot==0)&(x+d>0)&(x+d<319)&(y+d[:,None]>0)&(y+d[:,None]<239)
        w=np.exp(-.5*(d**2+d[:,None]**2)/max(256,px[i]/np.pi))*keep
        if w.sum()<1e-6 or ((edges(imgs[0])[18:79,18:79]**2).sum(2)*w).sum()<1.e-7:continue
        vals.append([i+1,*[align(imgs[0],img,w) for img in imgs[1:]]])
    for cap in caps:cap.release()
    v=np.array([v0[1:] for v0 in vals])
    print(ep,len(vals),np.round(v[:,:,:2].mean(0),6).tolist(),'border',np.sum((abs(v[:,:,2:])==16).any(2),axis=0),flush=True)
    return tile,dict(episode=ep,task=task,n=len(vals),mean=v.mean(0).tolist(),frames=vals)
mapping={'C 4000':out/'4000step/C/inference'}
if '--paired' in sys.argv:
    mapping.update({'C 4030':root/'control4030','C + edges 4030':root/'edge4030'})
else:
    mapping.update({'No memory':root/'off','First only':root/'anchor','Arm excluded':root/'exclude_arm'})
    EPS=[EPS[0],EPS[1],EPS[5]]
tiles=[];episodes=[]
for values in EPS:
    img,d=evaluate(*values,mapping);tiles.append(img);episodes.append(d)
header=np.full((48,tiles[0].shape[1],3),(30,24,18),np.uint8)
for j,s in enumerate(['GT',*mapping]):
    cv2.putText(header,s,(144+j*228,31),0,.6,(193,237,210),1,cv2.LINE_AA)
name='paired' if '--paired' in sys.argv else 'memory_check'
cv2.imwrite(str(root/(name+'.png')),np.vstack([header,*tiles]))
(root/(name+'.json')).write_text(json.dumps(dict(columns=list(mapping),episodes=episodes)))
print('mean',np.array([d['mean'] for d in episodes]).mean(0)[:,:2])

