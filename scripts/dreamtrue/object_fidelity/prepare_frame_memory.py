"""Cache continuous train-only video evidence for recurrent appearance learning.
Predictions and labels are stored in independent files. Evaluation never reads this directory.
"""
from frame_memory_inputs import *
from prepare_surface_labels import root as cache, train_examples,native
from motion_partitions import split
from hand_response import commands,tracked
from common import bgr,pred,nframes,X,S
from concurrent.futures import ThreadPoolExecutor
import sys,time
pool=cache/'dense_motion'
def name(trajectory):return key(trajectory)+'.npz'
def inputs(r):
    file=name(r)
    n=nframes(r)
    with np.load(cache/'motion_fit'/file)as m,np.load(cache/'servo_fit'/file)as c:
        assert int(m['fold'])==int(c['fold'])==split(r)
        pose=m['pose']
        q,tr=commands(r)
        motors=tracked(tr,q[:,:,6],c['residual'])
        assert len(pose)==n and len(motors[0])==n
    with np.load(cache/'observation_fit'/file)as a,np.load(cache/'patch_fit'/file)as b:
        ref=b['ref']
        top=a['first']
    im=read_video(D/r['video'],[0])
    if (native/file).is_file():
        with np.load(native/file)as data:
            assert data['episode']==r['source_episode_index'] and str(data['task'])==r['task']
            raw=data['bgr']
    else:raw=bgr(pred(X/'train_C4000',r),range(n))
    assert len(raw)==n
    return r,(raw,im,ref,top,pose,motors)
def targets(r,d,origin):
    # Only the RGB and the loss weights below look at ground truth.
    n=nframes(r)
    with np.load(S/'gt'/name(r))as f:
        base=f['x'][...,7:9].copy()
    assert len(base)==(n+3)//4
    a=np.arange(SIDE)
    x=origin[:,0,None,None]+a[None,None,:];y=origin[:,1,None,None]+a[None,:,None]
    idx=np.arange(n)
    current=np.minimum((idx+2)//4,len(base)-1)
    mask=base[current[:,None,None],y,x]
    gt=bgr(D/r['video'],range(n))[idx[:,None,None],y,x]
    assert gt.shape==(n,SIDE,SIDE,3)
    with (d/'label'/name(r)).open('xb')as fp:np.savez(fp,gt=gt,importance=mask)
    return n
def main(rank,count,dry):
    torch.set_num_threads(1);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    net=material();rd=(ArmRenderer(),Fields())
    d=pool/('probe'+str(rank)if dry else 'train')
    for f in ('view','label'):(d/f).mkdir(parents=True,exist_ok=True)
    work=sorted(train_examples(),key=nframes,reverse=True)[rank::count]
    if dry:work=work[:2]
    done=lambda r:all((d/c/name(r)).exists()for c in ('label','view'))
    queue=[r for r in work if not done(r)]
    start=time.monotonic();total=0
    with ThreadPoolExecutor(2)as fetch:
        pending=[fetch.submit(inputs,r)for r in queue[:2]]
        last=None
        for i in range(len(queue)):
            r,(raw,im,ref,top,pose,motors)=pending.pop(0).result()
            if i+2<len(queue):pending.append(fetch.submit(inputs,queue[i+2]))
            inputs0=sequence(net,rd,raw,batchval(im),batchval(ref),torch.from_numpy(top).cuda().view(1,2),torch.tensor(pose,device='cuda'),motors)
            view,flow,origin,frame=inputs0
            assert torch.isfinite(frame).all() and view.size(3)==18
            where=origin.cpu().numpy()
            with (d/'view'/name(r)).open('xb')as out:
                np.savez(out,view=view.cpu().numpy(),flow=flow.cpu().numpy(),origin=where)
            if last:total+=last.result()
            last=fetch.submit(targets,r,d,where)
            del view,flow,origin,frame,inputs0
            if i<3 or i%10==9:print(i+1,len(queue),key(r),len(raw),round(time.monotonic()-start,3),torch.cuda.max_memory_reserved()//1048576)
        if last:total+=last.result()
    assert all(map(done,work))
    print('Done',len(work),total,round(time.monotonic()-start,3))
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),'--probe'in sys.argv)

