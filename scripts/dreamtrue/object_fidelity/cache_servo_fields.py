"""Out-of-fold canonical arm cues from the trained command response. No GT passed to the rasterizer."""
from servo_fields import Fields,commands,tracked
from motion_partitions import split
from prepare_surface_labels import train_examples,root as cache,key,nframes
import time,sys,numpy as np
def run(probe):
    render=Fields()
    pool=sorted(train_examples(),key=nframes,reverse=True)
    t=time.monotonic();frames=0
    out=cache/('field_trial' if probe else 'field_fit')
    out.mkdir(exist_ok=True)
    for j,r in enumerate(pool[:4 if probe else 432]):
        path=out/(key(r)+'.npy')
        if path.exists():continue
        q,tr=commands(r)
        with np.load(cache/'servo_fit'/(key(r)+'.npz'))as u:
            assert int(u['fold'])==split(r)
            d=u['residual']
            arm=u['rgba'][...,3]
        new=render(tracked(tr,q[:,:,6],d),slice(None,None,4))
        assert new.shape[:-1]==arm.shape
        hard=new[...,3]>127
        a=arm!=0
        iou=(hard&a).sum()/(hard|a).sum()
        depth=(new[...,4].astype('f')+256*new[...,5].astype('f'))*(170./32768.)
        err=np.abs(depth-arm)[hard&a]
        assert iou>.99 and np.median(err)<.62,(key(r),iou,np.median(err))
        with path.open('xb')as f:np.save(f,new)
        frames+=len(new)
        if j%40==0 or probe:print(j,frames,round(iou,5),round(float(np.median(err)),3),round(time.monotonic()-t,1))
    print('written',len(list(out.glob('*.npy'))),frames,round(time.monotonic()-t,1))
if __name__=='__main__':run('--probe'in sys.argv)

