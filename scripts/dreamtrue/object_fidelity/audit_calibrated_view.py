"""Audit recorded material projections against separately loaded held-back dev images."""
from audit_preview_limit import phases
from common import *
import sys,os
from pathlib import Path
import time,json
def run(tag,probe):
    cv2.setNumThreads(1)
    root=Path(os.environ["runroot"]);t=time.monotonic()
    folder=root/tag
    records=[]
    for j,r in enumerate(sorted(read_rows("dev"),key=nframes,reverse=True)[:1 if probe else 48]):
        with np.load(folder/(key(r)+".npz"))as f:
            origin=f['origin'];render=f['field'].astype('f')/255.
        v=render[:,:,:,3];col=render[:,:,:,:3];pre=render[:,:,:,5:]
        trust=render[:,:,:,4]
        with np.load(S/'gt'/(key(r)+'.npz'))as f:imgs=f['x']
        g=bgr(root/'actorVideo_2500_actor_dev48'/(key(r)+'.mp4'),list(range(0,nframes(r),4)))
        phases_ref=phases(r)
        for i,(u,w)in enumerate(origin.astype(int)):
            y=imgs[i,w:w+128,u:u+128]
            full=y[:,:,8]>0
            valid=y[:,:,7]>0
            if valid.sum()<128:continue
            used=valid & (v[i]>.8)
            baseline=g[i,w:w+128,u:u+128].astype('f')/255.
            actual=y[:,:,:3].astype('f')/255.
            seg=((v[i]>.5)&full).sum()/((v[i]>.5)|full).sum()
            q=(pre[i,:,:,3]>.5)
            overlap=(q&full).sum()/(q|full).sum()
            each=lambda a:np.abs((a-actual)[used]).sum()/max(1,used.sum()*3)
            stats=[seg,overlap,used.sum()/valid.sum(),each(col[i]),each(baseline),each(pre[i,:,:,:3]/pre[i,:,:,3:4].clip(.1,1)),float(trust[i][used].mean())if used.any()else 0]
            ph=next(k for k in ('at_ref_clear','at_ref_obscured','moved_clear','moved_obscured')if phases_ref[k][i*4])
            records.append([r['task'],key(r),i,ph]+list(map(float,stats)))
    for ph in ['at_ref_clear','moved_clear','moved_obscured','all']:
        vals=np.array([q[4:]for q in records if ph=='all'or q[3]==ph])
        if len(vals):print(ph,len(vals),vals.mean(0).round(4))
    if not probe:
        with (folder/'calibration.json').open('x')as f:json.dump(records,f)
    print('done',time.monotonic()-t)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

