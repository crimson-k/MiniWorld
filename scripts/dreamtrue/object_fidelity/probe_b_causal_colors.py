"""Independent pixel check. No learned position readout after the first image.
Follow a distinctive saturated colour in the first detected object. Report
all failures of visibility; do not assign a missing object a valid shift.
This is a diagnostic, not a change to the benchmark or a causal input.
"""
from probe_b_causal_score import *
from rgb_io import length
def hue_image(img):
    h,s,v=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
    return h.astype('i'),(s>=60)&(v>=38)
def seed_hue(b,m):
    h,s=hue_image(b)
    seed=s&(m>=127)
    counts=np.bincount(h[seed],minlength=180)
    acc=sum(np.roll(counts,i)for i in range(-5,6))
    return int(np.argmax(acc)),int(np.max(acc))
def blob(v,hue,seed):
    h,s=hue_image(v)
    q=(s&(np.abs((h-hue+90)%180-90)<=9)).astype('uint8')
    n,labels,stats,pos=cv2.connectedComponentsWithStats(q,8)
    if n<=1:return None,0,0
    idx=1+np.argmax(stats[1:,-1])
    pixels=int(stats[idx,-1])
    if pixels<max(18,seed*.07):return None,pixels,0
    return pos[idx],pixels,float(stats[1:,-1][stats[1:,-1]>seed*.08].sum()/pixels)
def compare(r,tag):
    files=[tmp/name/(key(r)+'.npy')for name in ['base',tag+'p',tag+'n']]
    if not all(x.exists()for x in files):return
    data=[np.load(x,mmap_mode='r')for x in files]
    n=length(r)
    with np.load(out/'base'/(key(r)+'.npz'))as f:m=f['m'][0,0]
    hue,seed=seed_hue(data[0][0],m)
    if seed<25:
        print(key(r),'no distinct colour',seed);return
    marker=np.asarray([[[np.nan,np.nan,a,g]if c is None else [*c,a,g]for c,a,g in (blob(img,hue,seed)for img in seq)]for seq in data])
    pads=proj(arm_frames(r,np.arange(n))[...,:3])
    arms=robot(r,range(n))[...,3]
    # Include complete local silhouette inside the FK envelope. Contact with
    # dark parts of the target can also reduce the score, so this is conservative.
    overlap=np.zeros((2,n,2),float)
    for i in range(n):
        region=cv2.dilate(np.uint8(arms[i]>0),np.ones((11,11),'uint8'))>0
        tips=np.zeros((240,320),'uint8')
        for x,y in np.rint(pads[i]).astype(int):
            cv2.circle(tips,(int(x),int(y)),35,1,-1)
        dark=[(cv2.cvtColor(arr[i],cv2.COLOR_BGR2GRAY)<84)&region for arr in data]
        for j,b in enumerate(dark[1:]):
            for t,mask in enumerate([region,tips>0]):
                v=((dark[0]|b)&mask).sum()
                overlap[j,i,t]=((dark[0]&b)&mask).sum()/v if v>=28 else np.nan
    track=marker[:,:,0]
    def stats(a,b):
        select=(np.arange(n)>=a*n)&(np.arange(n)<b*n)
        valid=np.isfinite(track).all(0)&select
        for x in marker:
            valid&=(x[:,2]>.20*seed)&(x[:,2]<3*seed)
        d=track[:,valid]
        delta=d[1:]-d[0:1]
        area=marker[1:,valid,2]/np.maximum(marker[0,valid,2],1)
        def safe(x):
            if np.size(x)==0:return []
            return [float(np.round(np.nanmean(u),4)) if np.any(np.isfinite(u))else None for u in x]
        return dict(n=int(select.sum()),visible=int(valid.sum()),x=safe(d),offset=safe(delta),
                    area=safe(area),arm_iou=safe(overlap[:,select,0]),tip_iou=safe(overlap[:,select,1]))
    result=dict(key=key(r),tag=tag,hue=hue,seed=seed,pre=stats(0,.35),ramp=stats(.40,.65),last=stats(.65,1.),tail=stats(.8,1.),
        x=[[float(round(z,3)) if np.isfinite(z)else None for z in row]for row in track])
    dest=out/'color_check'/tag;dest.mkdir(exist_ok=True,parents=True)
    target=dest/(key(r)+'.json')
    if not target.exists():target.write_text(json.dumps(result,allow_nan=False))
    s=result['last']
    print(key(r),tag,hue,seed,s['visible'],s['n'],s['offset'],s['area'],s['tip_iou'])
if __name__=='__main__':
    ids=set(map(int,sys.argv[2:]))
    for r in rows('dev')+rows('test'):
        if r['episode_index'] in ids:
            for tag in sys.argv[1].split(','):compare(r,tag)
