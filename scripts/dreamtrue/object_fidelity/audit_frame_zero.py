"""Blind reconstruction of the first observed image, saved before orientation auditing."""
from detect_photo_shape import VisualPrior
from emit_actor_layers import *
import numpy as np,cv2
from rgb_io import rows
@torch.inference_mode()
def once(model,locator,command,r):
    im=batchval(read_video(D/r['video'],[0]))
    first,top=anchor(locator,im,batchval(robot(r,[0])))
    a=torch.from_numpy(arm_frames(r,[0])).cuda()
    P,R,Q,U=command_infer(command,(F.avg_pool2d(first,2),top.float(),a[None]))
    j,p,B,v,err=model.match(first,top,Q.reshape(-1,3)[0])
    inp=first[0,:3].permute(1,2,0)
    loc=first[0,4]
    pred=v[:,:,:3]+.87*(1.-v[:,:,3:4])
    delta=(pred-inp).abs()*(loc+v[...,3]).clamp_max(1.)[...,None]
    display=torch.cat([inp,pred,(delta*2.).clamp(0,1),torch.stack([loc,v[:,:,3],v[:,:,3]],2)],1)
    return dict(rgb=byte(display).cpu().numpy(),index=int(j),P=p.cpu().numpy(),R=B.cpu().numpy(),start=Q.reshape(-1,3)[0].cpu().numpy(),err=float(err),origin=top.cpu().numpy())
def run(tag,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    prior=VisualPrior(tag)
    detector=reader();cmd=load_cmd("motion_first_5100")
    work=sorted(rows("dev"),key=length,reverse=True)
    assert len(work)==48
    dest=root/(tag+"_tight_fit_t0"+("_trial"if probe else ""))
    dest.mkdir(exist_ok=False)
    t=time.monotonic()
    for r in work[:1 if probe else 48]:
        record=once(prior,detector,cmd,r)
        with (dest/(key(r)+'.npz')).open('xb')as f:np.savez(f,**record)
        print('inferred',key(r),record['index'],round(record['err'],3),round(time.monotonic()-t,3),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run(sys.argv[1],'--probe'in sys.argv)

