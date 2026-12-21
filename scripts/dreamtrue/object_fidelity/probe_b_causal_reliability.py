"""Offline reliability checks for paired temporal-attention interventions.
Score the whole roll-out. Missing objects stay missing, never counted as moves.
Model masks are checked independently by forward/backward RGB patch tracking.
"""
from probe_b_causal_score import *
def avg(x):
    x=np.asarray(x,float)
    x=x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else None
def finite(v):
    v=np.array(v,dtype=float)
    return np.where(np.isfinite(v),np.round(v,4),None).tolist()
def sample(r,tag,axis=0):
    lm=read(r,tag)
    base,_,m0,_=pack(r,'base')
    edit,_,m1,coef=pack(r,tag)
    n=len(m0)
    a=np.array(lm['area0']);b=np.array(lm['area'])
    ok=a>60
    seen=ok&(b>60)&(b/a.clip(1)>.5)&(b/a.clip(1)<2)
    ctr=np.array(lm['mask_x'])-np.array(lm['mask0'])
    pos=np.array(lm['readout'])-np.array(lm['base'])
    lk=np.array([[q if q else [np.nan]*5 for q in row]for row in lm['tracks']])
    uv=lk[:,0,:2]
    shape=np.full(n,np.nan);sim=shape.copy();area=shape.copy()
    u=np.isfinite(uv[:,0])&ok
    for i in np.flatnonzero(u):
        dx,dy=np.rint(uv[i]).astype(int)
        # Aligned with optical flow only for offline shape/texture checks.
        tr=np.float32([[1,0,-dx],[0,1,-dy]])
        mask=cv2.warpAffine(m1[i],tr,(320,240),flags=cv2.INTER_NEAREST)>127
        ref=m0[i]>127
        union=(ref|mask).sum()
        if not union:continue
        shape[i]=(ref&mask).sum()/union
        pix=cv2.dilate(np.uint8(ref),np.ones((7,7),'uint8'))>0
        z=cv2.warpAffine(edit[i],tr,(320,240),flags=cv2.INTER_NEAREST)
        x=base[i][pix].astype(float);y=z[pix].astype(float)
        x-=x.mean(0);y-=y.mean(0)
        sim[i]=(x*y).sum()/max(np.sqrt((x*x).sum()*(y*y).sum()),1e-5)
        area[i]=(b[i]/a[i])
    def span(start,stop):
        ix=(np.arange(n)>=start*n)&(np.arange(n)<stop*n)
        same=ix&seen
        good=same&u
        return dict(n=int(ix.sum()),eligible=int(sum(ix&ok)),both=int(sum(same)),tracked=int(sum(good)),
                    lk=avg(uv[good,axis]),orthogonal=avg(abs(uv[good,1-axis])),
                    center=avg(ctr[same,axis]),pose_readout=avg(pos[same,axis]),
                    visibility=avg(seen[ix&ok]),area_ratio=avg((b/a.clip(1))[ix&ok]),
                    iou=avg(shape[ix&ok]),correlation=avg(sim[ix&ok]),
                    arm=avg(lk[ix,1,2]),tip=avg(lk[ix,2,2]),
                    arm_error=avg(np.array(lm['photo'],float)[ix,1]))
    return dict(pre=span(0,.20),ramp=span(.25,.65),last=span(.65,1.),tail=span(.8,1.),all=span(0,1),
                shape=finite(shape),sim=finite(sim),lk=finite(uv[:,axis]),
                center=finite(np.where(seen,ctr[:,axis],np.nan)),arm=finite(lk[:,1,2]),tip=finite(lk[:,2,2]),
                norm=avg(coef[...,0]) if coef is not None else None)
def main(tag,ids):
    dest=out/'reliability'/tag
    dest.mkdir(parents=True,exist_ok=True)
    for r in rows('dev')+rows('test'):
        if r['episode_index'] not in ids:continue
        if not all((out/(tag+s)/(key(r)+'.npz')).exists()for s in 'pn'):continue
        path=dest/(key(r)+'.json')
        if not path.exists():
            with np.load(out/(tag+'p')/(key(r)+'.npz')) as f:
                opts=json.loads(str(f['settings']))
            axis=1 if opts.get('axis',2)==1 else 0
            data=dict(tag=tag,key=key(r),axis=axis)
            for s in 'pn':data[s]=sample(r,tag+s,axis)
            path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
        data=json.loads(path.read_text())
        v=[data[s]['last'] for s in 'pn']
        def fmt(k):
            return '/'.join('-'if d[k] is None else f'{d[k]:.2f}'for d in v)
        print(tag,r['episode_index'],fmt('lk'),fmt('center'),fmt('iou'),fmt('correlation'),fmt('arm'),fmt('tip'),fmt('tracked'),v[0]['eligible'])
if __name__=='__main__':
    for tag in sys.argv[1].split(','):main(tag,set(map(int,sys.argv[2:])))

