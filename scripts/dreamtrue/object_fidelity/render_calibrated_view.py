"""Inspect previously forecast motion and the learned projection, without test annotations."""
from neural_photo_surface import *
from sample_actor_view import *
from pose_correspondences import VisualPrior,preview,location
from render_training_volumes import unpack,pack
from surface_patches import root
import time,sys,os
def load_light(tag,probe=False):
    st=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=False)
    assert set(st['keys'])<=set(map(key,rows('fit')))
    if not probe:assert len(st['keys'])==432
    n=NeuralSurface().cuda().eval().to(memory_format=torch.channels_last)
    n.load_state_dict(st['model'])
    return n
def renders(prior,net,pose,origin,code,basis):
    q=preview(prior,pose,origin,(code,basis,None),128)
    camera=coordinate(128,128,pose.device).T[None].reshape(1,2,128,128)+origin[:,:,None,None]
    p,r0,r=location(pose)
    view=r@basis
    with torch.autocast('cuda',torch.bfloat16):
        c,m,u=net(unpack(pack(q)),camera,code,p,view)
    return cat(c,m.sigmoid(),u.exp(),q)
def packet(r,suffix):
    assert suffix in ['followPhoto_2100_pose','measuredTrust_1600_dt4','combined']
    name=key(r)
    source=root/'followPhoto_2100_pose'
    z=np.load(source/(name+'.npy'))
    with np.load(source/(name+'.npz'))as pred:
        idx=int(pred['estimate']);axis=pred['view'];err=float(pred['error'])
    if suffix in ('measuredTrust_1600_dt4','combined'):
        y=np.load(root/'measuredTrust_1600_dt4'/(name+'.npy'))
        if suffix=='combined':y[:,:3]=.76*z[:,:3]+.24*y[:,:3]
        z=y
    p=torch.as_tensor(z,device='cuda')
    k=torch.full((len(z),),idx,device=p.device,dtype=torch.long)
    B=torch.as_tensor(axis,device=p.device)[None].expand(len(z),3,3)
    return p,k,B,err
@torch.inference_mode()
def run(tag,mode,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    prior=VisualPrior("softPhotos");net=load_light(tag,probe)
    dest=root/(tag+'_'+mode+'_look'+('_probe'if probe else ''))
    dest.mkdir(exist_ok=False)
    t=time.monotonic()
    for j,r in enumerate(sorted(rows('dev'),key=length,reverse=True)[:1 if probe else 48]):
        p,idx,axis,error=packet(r,mode)
        assert len(p)==length(r)
        p,idx,axis=p[::4],idx[::4],axis[::4]
        origin=logical_crop(p)
        fields=[]
        for i in torch.arange(len(p),device=p.device).split(16):
            paint=renders(prior,net,p[i],origin[i].float(),idx[i],axis[i])
            fields.append(paint)
        images=torch.cat(fields)
        assert torch.isfinite(images).all()
        with (dest/(key(r)+'.npz')).open('xb')as dst:
            np.savez(dst,origin=origin.cpu().numpy(),field=byte(images).cpu().numpy(),error=error)
        if j%12==0:print(j,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],'--probe'in sys.argv)

