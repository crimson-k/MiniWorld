"""Offline, paired scoring. The base output defines pixel support for all signs.
Read RGB before encoding so codec changes do not count as causal changes.
"""
import os,sys,json,numpy as np,cv2
from pathlib import Path
from probe_b_steer_pixel import points,track,proj
from appearance_fk import arm_frames
from rgb_io import robot,key,rows
out=Path(os.environ['cause'])
tmp=Path(os.environ['cwork'])
cv2.setNumThreads(1)
def pack(r,tag):
    p=(out/tag/(key(r)+'.npz'))
    with np.load(p) as f:
        a=f['m'][:,0]
        x=proj(f['p'])
        strength=f['track'] if 'track' in f else None
    rgb=np.load(tmp/tag/(key(r)+'.npy'),mmap_mode='r')
    assert len(a)==len(x)==len(rgb)
    return rgb,x,a,strength
def center(m):
    w=np.clip((m.astype('f')/255.-.45)*4,0,1)
    den=w.sum((1,2))
    return np.stack([(w.sum(1)*np.arange(320)).sum(1),(w.sum(2)*np.arange(240)).sum(1)],-1)/den[:,None].clip(1),den
def read(r,tag):
    q=out/tag/(key(r)+'.json')
    if q.is_file():return json.loads(q.read_text())
    a,p,m,_=pack(r,'base')
    b,p2,m2,s=pack(r,tag)
    assert np.array_equal(a[0],b[0])
    n=len(a)
    pads=proj(arm_frames(r,np.arange(n))[...,:3])
    arm=robot(r,range(n))[...,3]
    t=[];img=[]
    def mean(a):return float(np.mean(a))if len(a) else None
    for i in range(n):
        u=cv2.cvtColor(a[i],cv2.COLOR_BGR2GRAY)
        v=cv2.cvtColor(b[i],cv2.COLOR_BGR2GRAY)
        rois=points(u,m[i],arm[i],pads[i])
        t.append(track(u,v,rois))
        area=cv2.dilate(np.uint8(m[i]>128),np.ones((11,11),np.uint8))>0
        rob=arm[i]>0
        e=cv2.absdiff(a[i],b[i]).astype('f').mean(2)
        gray=lambda x:cv2.Laplacian(x,cv2.CV_32F)**2
        obj=area&~rob
        img.append([mean(e[obj]),mean(e[rob&~area]),mean(e[~rob&~area]),mean(gray(u)[obj]),mean(gray(v)[obj])])
    c,d=center(m);h,g=center(m2)
    data=dict(id=r['episode_index'],tag=tag,readout=p2.tolist(),base=p.tolist(),tracks=t,photo=img,
              mask_x=h.tolist(),mask0=c.tolist(),area=g.tolist(),area0=d.tolist(),
              norm=None if s is None else s.mean((0,1)).tolist())
    q.write_text(json.dumps(data,allow_nan=False))
    return data
def pair(r,plus,minus,j=0):
    a,b=[read(r,k) for k in [plus,minus]]
    n=len(a['base'])
    v=np.asarray(a['readout'])-np.asarray(b['readout'])
    ma=np.asarray(a['mask_x'])-np.asarray(b['mask_x'])
    q=np.array([a['area0'],a['area'],b['area']])
    eligible=q[0]>60
    visible=eligible&(q[1:].min(0)>60)&(q[1:].max(0)<q[0]*2)&(q[1:].min(0)>q[0]*.5)
    t=np.array([[[v if v is not None else [np.nan]*5 for v in row]for row in item['tracks']]for item in [a,b]])
    lk=t[0,:,:,j]-t[1,:,:,j]
    photo=np.array([a['photo'],b['photo']],float)
    d={}
    def stat(x):
        z=x[np.isfinite(x)]
        return round(float(np.mean(z)),4)if len(z)else None
    for tag,i in [('pre',np.arange(n)<int(.20*n)),('ramp',(np.arange(n)>=.25*n)&(np.arange(n)<.65*n)),('last',np.arange(n)>=.65*n),('all',np.arange(n)>0)]:
        ok=i&visible
        d[tag]=dict(readout=stat(v[i,j]),vis_est=stat(v[ok,j]),center=stat(ma[ok,j]),n=int(i.sum()),visible=int(ok.sum()),eligible=int((i&eligible).sum()),
                    lk_x=stat(lk[i,0]),lk_med=stat(lk[i&visible,0]),lk_count=int(np.isfinite(lk[i,0]).sum()),
                    lk_abs_arm=stat(abs(lk[i,1])),arm_shift=stat(t[:,i,1,2]),pad_shift=stat(t[:,i,2,2]),
                    area_ratio=stat(q[1:,i&eligible]/q[None,0,i&eligible]),mae=[stat(photo[:,i,k]) for k in range(3)],
                    edges=stat(np.sqrt(photo[:,ok,4]/np.maximum(photo[:,ok,3],1))))
    return d
if __name__=='__main__':
    plus,minus=sys.argv[1:3]
    ids=set(map(int,sys.argv[3:]))
    data={}
    for r in rows('dev')+rows('test')+rows('fit'):
        if r['episode_index'] not in ids:continue
        if not all((out/tag/(key(r)+'.npz')).exists() for tag in (plus,minus)):continue
        d=pair(r,plus,minus,int(os.getenv('AXIS','0')))
        data[key(r)]=d
        print(key(r),'pre',d['pre']['readout'],'last',d['last'])
    if data:
        path=out/(plus+'_'+minus+'.json')
        if path.exists():data={**json.loads(path.read_text()),**data}
        path.write_text(json.dumps(data,indent=1,allow_nan=False))
