"""Read-only provenance audit: is each cached C forecast the exact source of the prior C generated MP4?
No data tensors are returned or supplied to another model. This produces a checksum receipt only.
"""
from pathlib import Path as P
import os,sys,tempfile,json,time,subprocess as sp
import numpy as np
from rgb_io import rows,key,sha,pred,X,length
p=P(os.environ['mem'])
mc=P(os.environ['mc'])
source=P(os.environ['scene'])/'native_dev_4000'/'raw'
def verify(r,location,step,split):
    archive=location/(key(r)+'.npz')
    video=pred(X/('train_C'+step),r)
    assert r['split']=='train' and video.is_file()
    with np.load(archive)as z:
        assert int(z['episode'])==r['source_episode_index']and str(z['task'])==r['task']
        checkpoint=str(z['step'])
        frames=z['bgr']
        assert frames.shape==(length(r),240,320,3)
    with tempfile.TemporaryDirectory(prefix='miniworld_generated_audit_')as tmp:
        reference=P(tmp)/'compare.mp4'
        sp.run(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','320x240','-r','30','-i','pipe:0',
            '-an','-threads','1','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(reference)],
            input=frames[...,::-1].copy().tobytes(),check=True)
        a=sha(video);b=sha(reference)
    assert a==b,(r['episode_index'],a,b,step)
    return dict(step=step,split=split,identifier=key(r),checkpoint=checkpoint,generated_video=str(video),checksum_original=a,checksum_captured=b)
if __name__=='__main__':
    mode=sys.argv[1];t=time.monotonic()
    data=[]
    for root,step,split,n in [(source,'4000','dev',48),(mc/'native_train_C4000','4000','fit',96),(mc/'native_dev_C3000','3000','dev',48)]:
        order=sorted([r for r in rows(split)if(root/(key(r)+'.npz')).exists()],key=length,reverse=True)
        assert len(order)==n
        if mode=='probe':order=order[:1]
        for j,r in enumerate(order):
            data.append(verify(r,root,step,split))
            if j%20==0:print('SHA256 matched',split,step,j+1,len(order),round(time.monotonic()-t,2))
    file=p/('generated_provenance_'+mode+'.json')
    if not file.is_file():file.write_text(json.dumps(data,indent=2))
    print('verified generated MP4s',len(data))
