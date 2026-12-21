"""Separate diagnostic of photometric texture retention using an independent ViT-S.
No scores from this file are benchmark results. Raw renders are immediately discarded.
The generator, public scores and export routines are not modified.
"""
from emit_actor_layers import *
from sample_actor_view import base_model,suite
from patch_feature_teacher import make_teacher
from tempfile import TemporaryDirectory
from pathlib import Path
from rgb_io import sha
import os
dev=Path(os.environ["localdir"])/"development48"
@torch.inference_mode()
def inspect(net,x,crops,valid):
    def vec(arr):
        z=torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        features=[]
        for start in range(0,len(z),64):
            m=(z[start:start+64,:,:, [2,1,0]].permute(0,3,1,2).float()/255.-torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None])/.225
            features.append(F.normalize(net(m),dim=-1))
        return torch.cat(features)
    data=[];rms=[];mae=[];relative=[]
    for frame,(u,v,w,h),ok in zip(range(len(x)),crops,valid):
        if not ok:continue
        patch=x[frame,v:v+h,u:u+w].copy()
        data.append(cv2.resize(patch,(196,154),interpolation=cv2.INTER_CUBIC))
        b=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype('f')
        rms.append(cv2.Laplacian(b,-1).std())
    return vec(np.stack(data)),np.mean(rms)
import cv2
def trial(probe):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    system=suite()
    actor=base_model()
    judge=make_teacher()
    start=time.monotonic()
    log=[];pool=sorted(rows('dev'),key=length,reverse=True)
    for j,r in enumerate(pool[:1 if probe else 48]):
        name=key(r);n=length(r)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        with np.load(S/'native_dev_4000'/'raw'/(name+'.npz'))as p:
            x=render_actor(actor,inputs_for(r,system),p['bgr'])
        f=root/'actorVideo_2500_actor_dev48'/(name+'.mp4')
        y=read_video(f,range(n))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        with np.load(dev/(name+'.npz'))as q:
            crop=q['crops'];valid=q['valid']
        gt=read_video(D/r['video'],range(n))
        with TemporaryDirectory(dir=root)as tmp:
            a=Path(tmp)/'fore.mp4';b=Path(tmp)/'still.mp4'
            video_write(a,x);video_write(b,gt)
            assert sha(a)==sha(f)or np.array_equal(read_video(a,range(n)),y)
            g1=read_video(b,range(n))
        output=[inspect(judge,m,crop,valid)for m in (gt,g1,x,y)]
        sim=lambda a,b:float((output[a][0]*output[b][0]).sum(1).mean())
        diff=lambda a,b:float(np.abs(a.astype('f')-b).mean())
        record=[sim(0,1),sim(0,2),sim(0,3),sim(2,3),diff(gt,g1),diff(gt,x),diff(gt,y),diff(x,y)]+[float(c[1])for c in output]
        log.append((name,record))
        if not j%8:print(j,np.mean([r[1]for r in log],axis=0).round(5).tolist(),round(time.monotonic()-start,2))
    print('mean',np.mean([r[1]for r in log],axis=0).round(6).tolist())
    if not probe:
        with (root/'photo_transfer_vits_development48.json').open('x')as f:json.dump(log,f)
if __name__=='__main__':trial('--probe'in sys.argv)

