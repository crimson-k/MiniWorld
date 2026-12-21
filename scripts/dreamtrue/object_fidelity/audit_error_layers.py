"""Offline examination of material and boundary errors. Auxiliary diagnostics only."""
from audit_preview_limit import phases
from common import read_rows,nframes,D,S,key,bgr
import cv2,sys,numpy as np,time,os,json
from pathlib import Path
area=Path(os.environ["localdir"]);root=Path(os.environ["runroot"])
def sums(ref,pred,select):
    delta=pred-ref
    y=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY)
    a=cv2.cvtColor(pred,cv2.COLOR_BGR2GRAY)
    lap=lambda image:image-cv2.GaussianBlur(image,(5,5),1.)
    high,observed=lap(a),lap(y)
    output={}
    for tag,m in select.items():
        mask=m
        accepted=np.count_nonzero(mask)
        if accepted==0:continue
        err=delta[mask]
        output[tag]=np.array([accepted,np.abs(err).mean(1).sum(),(err**2).mean(1).sum(),np.abs(high[mask]-observed[mask]).sum(),np.abs(high[mask]).sum(),np.abs(observed[mask]).sum(),(high[mask]*observed[mask]).sum(),np.square(high[mask]).sum(),np.square(observed[mask]).sum()])
    return output
def run(probe):
    cv2.setNumThreads(1)
    tags=['B','actorVideo_2500_actor']
    s={}
    t=time.monotonic()
    for j,r in enumerate(sorted(read_rows('dev'),key=nframes,reverse=True)[:1 if probe else 48]):
        data=json.loads((area/'development48'/(key(r)+'.json')).read_text())
        with np.load(area/'development48'/(key(r)+'.npz'))as q:
            crops,ok=q["crops"][::4],q["valid"][::4]
        with np.load(S/'gt'/(key(r)+'.npz'))as q:mask=q["x"][...,7:9].copy()
        ids=list(range(0,nframes(r),4))
        ph=phases(r)
        gt=bgr(D/r["video"],ids)
        assert len(gt)==len(mask)
        for label in tags:
            pred=bgr(data[label]['source'] if label in data else root/(label+'_dev48')/(key(r)+'.mp4'),ids)
            for i,(a,b,c,v) in enumerate(zip(gt,pred,crops,ok)):
                if not v:continue
                x,y,w,h=c
                visible,full=[z>0 for z in mask[i].transpose(2,0,1)]
                edge=cv2.morphologyEx(visible.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((5,5),'uint8'))>0
                interior=visible&~edge;hidden=(~visible)&full&(~edge);context=(~full)&(~edge)
                selected={'inside':interior,'boundary':edge,'occluder':hidden,'surroundings':context}
                region=np.zeros_like(visible,dtype=bool);region[y:y+h,x:x+w]=True
                results=sums(a.astype('f'),b.astype('f'),{n:q&region for n,q in selected.items()})
                mode=next(n for n in ['at_ref_clear','at_ref_obscured','moved_clear','moved_obscured']if ph[n][4*i])
                for k,e in results.items():
                    for task,p in [('all',mode),('all','all'),(r['task'],mode),(r['task'],'all')]:
                        q=(label,task,p,k)
                        if q not in s:s[q]=np.zeros(9)
                        s[q]+=e
        if j%12==0:print(j,round(time.monotonic()-t,1))
    for lab in tags:
        for mode in ['all','at_ref_clear','moved_clear','moved_obscured']:
            collect={k[-1]:v for k,v in s.items() if k[:3]==(lab,'all',mode)}
            denom=sum(v[2]for v in collect.values())
            for k,v in collect.items():
                n=v[0]
                print(lab,mode,k,*np.round([v[2]/denom,v[1]/n,np.sqrt(v[2]/n),v[3]/n,v[4]/max(1.,v[5]),v[6]/np.sqrt(v[7]*v[8]+1.)],3))
    if not probe:
        with (root/'layer_error_development48.json').open('x')as f:json.dump([list(k)+v.tolist()for k,v in s.items()],f)
if __name__=='__main__':run('--probe'in sys.argv)

