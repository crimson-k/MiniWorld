"""Monocular initial object geometry, evaluated with the B causal controller.
Only the initial BGR observation and the command-derived arm image and silhouette
are image inputs. Read no episodes or reference labels inside the encoder.
"""
import os,torch,numpy as np,sys
from pathlib import Path
from torch.nn import functional as F
from surface_patches import anchor,batchval,root
from read_visible_view import ViewReader,unproject
from depth_object import MaterialPoints
from causal_surface import Surface
from rgb_io import key,rows,read_video,robot,D
def modules():
    allfit={key(r) for r in rows('fit')}
    assert len(allfit)==432 and not allfit.intersection(key(r)for r in rows('dev')+rows('test'))
    def train_only(tag):
        m=torch.load(root/(tag+'.pt'),map_location='cpu',weights_only=True)
        assert set(m['keys'])==allfit
        return m
    seg=Surface();seg.load_state_dict(train_only('surface_4800')['model'])
    v=train_only('visible_7200')
    assert not v['uses_arm']
    pose=ViewReader(False);pose.load_state_dict(v['weights'])
    d=train_only('hullPoints_4200')
    assert d['volume']
    hull=MaterialPoints(True);hull.load_state_dict(d['weights'])
    return [m.eval().requires_grad_(False).cuda()for m in (seg,pose,hull)]
@torch.inference_mode()
def predict(mods,im,arm):
    seg,pose,hull=mods
    assert im.shape[1:]==(3,240,320) and arm.shape[1:]==(4,240,320)
    ref,origin=anchor(seg,im,arm)
    # Use only the initial-view encoder, bypass sequence and generated video.
    x=F.avg_pool2d(ref,2)
    a=pose.anchor((2*x-1).contiguous(memory_format=torch.channels_last))
    centers=pose.locate(x[:,4]);p=centers[:,:2]+origin
    off=pose.ref(torch.cat([a,centers/64,origin.float()/128],-1)).float()
    q=unproject(p+15*off[:,:2],.731+.12*off[:,2:3])
    ident=torch.eye(3,device=ref.device)[None].expand(len(q),-1,-1)
    dep,mask,*_=hull.geometry(ref,origin,torch.cat([q,q,ident.flatten(1)],1))
    assert torch.isfinite(q).all() and torch.isfinite(dep).all()
    return dict(location=q,prob=ref[:,3:5],top=origin,near=dep[:,0]+q[:,2,None,None],far=dep[:,1]+q[:,2,None,None])
def initial(r,mods):
    im=read_video(D/r['video'],[0])
    a=robot(r,[0])
    info=predict(mods,batchval(im),batchval(a))
    return {k:v[0].cpu().numpy() for k,v in info.items()}
def test():
    torch.set_num_threads(1)
    mods=modules()
    subset=rows('fit')+rows('test') if '--complete' in sys.argv else rows('dev')
    if '--trial'in sys.argv:subset=subset[:1]
    dest=Path(os.environ['cause'])/'initial'
    dest.mkdir(exist_ok=True)
    for r in subset:
        q=initial(r,mods)
        p=dest/(key(r)+'.npz')
        if not p.exists():
            with p.open('xb')as f:np.savez_compressed(f,**q)
        else:
            with np.load(p)as z:assert all(np.allclose(q[k],z[k],rtol=2.e-5,atol=5.e-6)for k in q)
        print("SAVED",key(r),np.round(q['location'],4),int((q['prob'][0]>.5).sum()),round(float(q['near'][q['prob'][0]>.5].mean()),4))
    print('count',len(subset),'peak',torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':test()
