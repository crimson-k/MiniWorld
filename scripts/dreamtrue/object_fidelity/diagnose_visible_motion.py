"""Development-only stress slices. Never imported by a generator.
Use the recorded motion (every fourth frame) *only for offline strand selection*.
Raw A/B/C, the frozen decoder and every official score remain unchanged.
"""
from rgb_io import *
from measure_objects import region
import sys,time
home=Path(os.environ['mem'])
cache=Path(os.environ['mc'])
ref=Path(os.environ['scene'])/'gt'
def annotations(r):
    assert r['split']=='train'
    with np.load(ref/(key(r)+'.npz'))as f:
        x=f['x'];pose=f['pose'].astype('f')
    displacement=np.linalg.norm(np.diff(pose[:,:3],axis=0),axis=1)
    angle=2*np.arccos(np.clip(np.abs((pose[1:,3:]*pose[:-1,3:]).sum(1)),0,1))
    # Effective travel of a point 40 mm from the target center. Exclude cuts / strong outliers.
    travel=np.r_[0,1000.*(displacement+.04*angle)]
    assert len(travel)==len(x)
    vis=(x[:,:,:,7]>0).sum((1,2));full=(x[:,:,:,8]>0).sum((1,2))
    occ=1-vis/np.maximum(1,full)
    return x,vis,occ,travel

def record(r):
    x,vis,occ,motion=annotations(r)
    flags=(motion>=6.)&(vis>=128)
    partial=(occ>=.2)&(occ<=.75)&(vis>=128)
    slices={'motion':flags,'partial':partial,'combined':partial&flags}
    # Select the most sustained camera-visible motion. This is fixed before reading any prediction.
    boxes=[]
    for i,m in enumerate(flags):
        if not m:continue
        mask=x[i,:,:,7]
        k=cv2.boundingRect(mask)
        ratio=vis[i]/float(max(1,k[2]*k[3]))
        extent=min(k[0],k[1],320-k[0]-k[2],240-k[1]-k[3])
        score=float(np.minimum(motion[max(1,i-3):i+4],20.).mean())
        quality=(1. if extent>=4 else .32)*min(1.,vis[i]/1000.)*min(1.,ratio/.45)
        boxes.append([int(i*4),int(k[0]+k[2]*.5),int(k[1]+k[3]*.5),round(float(occ[i]),3),round(float(motion[i]),2),round(quality*score,3)])
    region_map={int(i):region(x[i,:,:,:3],x[i,:,:,7],x[i,:,:,8],x[i,:,:,3]) for i in np.flatnonzero(flags|partial)}
    result=dict(task=r['task'],uid=key(r),ep=r['source_episode_index'],frames=len(x),boxes=boxes,metrics={})
    steps=['4000']
    for step in steps:
        paths={'B':home/('train_render'+step),'C':X/('train_C'+step),'M':home/('dev_ink'+step)/'atlas_focusink'}
        for tag,d in paths.items():
            frames=read_video(pred(d,r),range(0,length(r),4))
            detail={i:k(frames[i])for i,k in region_map.items()if k is not None}
            info={}
            for group,b in slices.items():
                f=[v for i,v in detail.items()if b[i]]
                info[group]=[len(f),np.nanmean(f,0).tolist()if f else None]
            result['metrics'][tag]=info
    return result

def main():
    probe=sys.argv[1]=='probe'
    clip=sorted(rows('dev'),key=length,reverse=True)
    assert len(clip)==48 and not(set(r['pair']for r in clip)&set(r['pair']for r in rows('test')))
    items=clip[:1]if probe else clip
    t=time.monotonic()
    info=[record(r)for r in items]
    print('elapsed',len(info),round(time.monotonic()-t,1))
    for part in ['motion','partial','combined']:
        for label in ['B','C','M']:
            v=[q['metrics'][label][part]for q in info]
            a=[b for count,b in v if count]
            print(part,label,len(a),sum(c for c,b in v),np.nanmean(a,0).round(4)if a else None)
    if not probe:(home/'dev_occlusion_motion_diagnostic.json').write_text(json.dumps(info))
if __name__=='__main__':main()
