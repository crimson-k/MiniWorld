"""Offline, region-level safeguards accompanying the primary WorldArena full-video score.
Only deployed outputs already scored can be compared. No local scores are used for rollout.
"""
import os,json,sys,time
from pathlib import Path as P
import cv2,numpy as np
from rgb_io import D,X,rows,key,length,pred,read_video,sha
from material_windows import cases,p
from measure_objects import region
cv2.setNumThreads(1)
folder=p/'subject_dev4000'
def facts(row):
    gt=P(os.environ['scene'])/'gt'/(key(row)+'.npz')
    with np.load(gt)as f:
        vis=f['x'];pose=f['pose']
    N=length(row)
    raw=read_video(D/row['video'],range(N))
    assert len(vis)==len(raw[::4])
    scorers=[]
    for i,g in enumerate(vis):
        check=region(raw[i*4],g[:,:,7],g[:,:,8],g[:,:,3])
        if check is None:continue
        step=np.linalg.norm(pose[min(len(pose)-1,i+1),:3]-pose[max(i-1,0),:3])
        diff=np.rad2deg(2*np.arccos(np.minimum(1.,np.abs(pose[max(0,i-1),3:]@pose[min(i+1,len(pose)-1),3:]))))
        scorers.append((i*4,check,bool((step>.008)|(diff>7.5))))
    return raw,scorers
def run(row,tag,raw,checks):
    episode=row['source_episode_index']
    uid=row['task']+'__'+str(episode)
    f=folder/'subject_consistency'/(tag+'__'+uid+'.json')
    score=json.loads(f.read_text())
    source={'C':X/'train_C4000','B':p/'train_render4000','H':p/'train_write4000',
        'M':p/'dev_ink4000'/'atlas_focusink','MF':p/'dev_ink4000'/'atlas_focusink_fixed',
        'ML':p/'dev_projected4000'/'contour','MR':p/'dev_ink4000'/'recent'}.get(tag,p/('train_'+tag+'4000'))
    video=pred(source,row)
    assert sha(video)==score['sha256']
    assert score['frames']==length(row)
    forecast=read_video(video,range(len(raw)))
    psnrs=np.asarray([cv2.PSNR(a,b)for a,b in zip(raw,forecast)])
    local=np.asarray([fn(forecast[k])for k,fn,_ in checks])
    times=np.asarray([k for k,fn,_ in checks])
    motion=np.asarray([m for k,fn,m in checks])
    occ=local[:,5]>.20
    def avg(d):
        if not len(d):return None
        return np.nanmean(d,0).tolist()
    score.update(psnr=float(psnrs.mean()),detail=avg(local),moving=avg(local[motion]),hidden=avg(local[occ]),movingcount=int(motion.sum()),hidden_count=int(occ.sum()),count=len(local),
        checkpoints=[dict(frame=int(k),moved=bool(m),hidden=bool(isocc),stats=stat)for k,m,isocc,stat in zip(times,motion,occ,local.tolist())])
    return score
if __name__=='__main__':
    tags=sys.argv[2].split(',')
    mode=sys.argv[1]
    clips=sorted([r for r in rows('dev')if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    assert len(clips)==8 and all(r['split']=='train' for r in clips)
    if mode=='probe':clips=clips[:1]
    scores={tag:[]for tag in tags}
    t=time.monotonic()
    for row in clips:
        raw,checks=facts(row)
        for tag in tags:
            scores[tag].append(run(row,tag,raw,checks))
    for tag,d in scores.items():
        if mode!='probe':
            dst=folder/('safeguard_'+tag+'.json')
            if not dst.exists():dst.write_text(json.dumps(d))
        def avg(k):return np.nanmean([item[k]for item in d if item[k] is not None],0)
        print(tag,len(d),np.round(np.r_[avg('subject_consistency'),avg('dino_similarity'),avg('dynamic_score'),avg('penalized'),avg('psnr'),avg('detail')[:3],avg('moving')[:3],avg('hidden')[:3]],5))
    print(len(clips),'elapsed',round(time.monotonic()-t,2))
