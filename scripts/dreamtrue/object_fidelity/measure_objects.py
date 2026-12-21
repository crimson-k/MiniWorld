"""Offline only. Compare decoded outputs to RGB and simulated visible surfaces.
No per-method registration or search for a convenient pose; larger pose errors count too.
"""
from common import *
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import time,sys
def region(gt,m,full=None,arm=None):
    if cv2.countNonZero(m)<128:return
    x,y,w,h=cv2.boundingRect(m)
    cut=np.s_[max(0,y-9):min(240,y+h+9),max(0,x-9):min(320,x+w+9)]
    g=gt[cut].copy();m=np.ascontiguousarray(m[cut])
    outer=cv2.dilate(m,np.ones((11,11),'uint8'))
    inner=cv2.erode(m,np.ones((5,5),'uint8'))
    valid=outer
    if arm is not None:
        hide=(arm[cut]>0)&(m==0)
        valid=cv2.bitwise_and(outer,255-cv2.dilate(hide.astype('uint8')*255,np.ones((3,3),'uint8')))
    band=cv2.bitwise_and(valid,cv2.dilate(m,np.ones((9,9),'uint8'))-cv2.erode(m,np.ones((9,9),'uint8')))
    def detail(gray):return gray.astype('float32')-cv2.GaussianBlur(gray,(7,7),1.35).astype('float32')
    gray=cv2.cvtColor(g,cv2.COLOR_BGR2GRAY)
    g_edge=cv2.bitwise_and(cv2.Canny(gray,25,65,L2gradient=True),band)
    g_count=cv2.countNonZero(g_edge)
    g_near=cv2.dilate(g_edge,None)
    high=detail(gray);texture=cv2.countNonZero(inner)
    contrast=cv2.mean(cv2.absdiff(high,0),mask=inner)[0]
    occluded=0 if full is None else 1-cv2.countNonZero(m)/max(1,cv2.countNonZero(full))
    def get(image):
        a=image[cut]
        y=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        a_edge=cv2.bitwise_and(cv2.Canny(y,25,65,L2gradient=True),band)
        count=cv2.countNonZero(a_edge)
        p=cv2.countNonZero(cv2.bitwise_and(a_edge,g_near))/max(1,count)
        r=cv2.countNonZero(cv2.bitwise_and(g_edge,cv2.dilate(a_edge,None)))/max(1,g_count)
        f1=(2*p*r/max(.00001,p+r)) if g_count>=10 else np.nan
        h=detail(y)
        # Mean absolute error of the high frequency component (gray levels).
        err=cv2.mean(cv2.absdiff(high,h),mask=inner)[0] if texture>=64 else np.nan
        energy=cv2.mean(cv2.absdiff(h,0),mask=inner)[0] if texture>=64 else np.nan
        mse=cv2.norm(g,a,cv2.NORM_L2SQR,outer)/(3*cv2.countNonZero(outer))
        return [10*np.log10(65025/max(1.e-8,mse)),f1,err,energy,contrast,occluded]
    return get
def score(r,groups,split,stride=4):
    n=nframes(r);idx=range(0,n,stride)
    source=bgr(D/r['video'],range(n))
    if r['split']=='train':
        d=np.load(S/'gt'/(key(r)+'.npz'))['x']
        vis=d[:,:,:,7].copy();full=d[:,:,:,8].copy();arm=d[:,:,:,3].copy()
    else:
        masks=S/'test_metrics'/(key(r)+'.npz')
        f=np.load(masks);vis,full=f['vis'],f['full'];arm=fk(r)[::4,:,:,3].copy()
    assert stride==4
    views=[region(source[j],vis[i],full[i],arm[i]) for i,j in enumerate(idx)]
    row=dict(task=r['task'],ep=r['source_episode_index'],t=n,metrics={})
    for name,loc in groups.items():
        path=pred(loc,r)
        if not path.exists():continue
        data=bgr(path,range(n))
        diffs=[cv2.PSNR(x,y) for x,y in zip(source,data)]
        fine=np.array([roi(data[j]) for roi,j in zip(views,idx) if roi is not None])
        occ=fine[:,5]>.20
        row['metrics'][name]={'psnr':np.mean(diffs),'detail':np.nanmean(fine,axis=0).tolist(),'count':len(fine),'occ':np.nanmean(fine[occ],axis=0).tolist() if occ.any() else None,'occ_count':int(occ.sum())}
    return row
def summary(rows,keys):
    ret={}
    for k in keys:
        vals=[row['metrics'][k] for row in rows if k in row['metrics']]
        if not vals:continue
        m=np.nanmean([[r['psnr']]+r['detail'] for r in vals],0).round(4)
        occ=[r['occ'] for r in vals if r['occ']]
        o=np.nanmean(occ,0).round(4) if occ else None
        ret[k]=dict(count=len(vals),mean=m.tolist(),occ=o.tolist() if o is not None else None)
        print(k,len(vals),'PSNR,ROI,edgeF1,textureErr,contrast,gtContrast,occ',m,'occluded',o,flush=True)
    return ret
def evaluate(rows,groups,where,probe,workers=4):
    if probe:rows=sorted(rows,key=nframes,reverse=True)[:workers]
    t=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        result=list(pool.map(lambda r:score(r,groups,r['split']),rows))
    stats=summary(result,groups.keys())
    if not probe:where.write_text(json.dumps(dict(results=result,stats=stats),indent=2))
    print('sec',round(time.monotonic()-t,2),flush=True)
