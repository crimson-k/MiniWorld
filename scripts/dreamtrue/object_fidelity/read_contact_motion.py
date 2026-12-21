"""Apply a contact-conditioned motion estimate to the development videos.
Image and dynamic signals are forecasts only. No measurement or true image is loaded.
"""
from grip_contact_motion import *
from moving_prior_inputs import deployment
from sealed_camera_stream import read
from surface_patches import root
from rgb_io import rows,key,length
from common import E
import time,sys,numpy as np
def model(tag):
    packet=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(packet['keys'])==set(map(key,rows('fit')))
    m=ContactKalman(packet['mode']).cuda().eval()
    m.load_state_dict(packet['model'])
    return m
def observe(pack,prior,motion,field):
    _,_,_,_,_,p,_,tf,*_=pack
    photo,code,basis,error=prior
    h=tf[:,[6,7,8,16,17,18]]
    camera=torch.tensor(E,device=p.device,dtype=torch.float)
    pads=camera[:,:3]@h
    pads[...,3]+=camera[:,3]
    g=field(pads[None],photo[None],code,basis)
    return p[None],photo[None],motion[None],pads[None],g,torch.ones(1,device=p.device,dtype=torch.bool)
def estimate(net,inputs):
    (x,r,q,quality),part,contact=net(inputs)
    full=cat(x,q.expand_as(x),r.flatten(-2),inputs[1][...,15:16])
    return full[0],contact[0].sigmoid(),quality[0].sigmoid()
@torch.inference_mode()
def infer(tags,probe,only8=False):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    layer=FingerField().cuda()
    pool=sorted(rows('dev'),key=length,reverse=True)
    assert len(pool)==48
    models={t+'_touch'+('_probe'if probe else ''):model(t)for t in tags}
    for t in models:(root/t).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(pool[:1 if probe else len(pool)]):
        _,pack=read(r,'4000')
        k=key(r)
        local=torch.from_numpy(np.load(root/'slipFitphysical_4300_contact'/(k+'.npy'))).cuda()
        data=observe(pack,deployment(r),local,layer)
        if j==0:
            h=len(local)//2
            prefix=tuple(x[:,:h]for x in data[:-1])+(data[-1],)
        for t,m in models.items():
            p,c,u=estimate(m,data)
            if j==0:
                q=estimate(m,prefix)[0]
                e=(q-p[:h]).abs().amax().item()
                print(t,'prefix',e);assert e<.0001
            assert torch.isfinite(p).all() and torch.isfinite(c).all()
            np.save(root/t/(k+'.npy'),p.cpu().numpy())
            np.savez(root/t/(k+'.npz'),contact=c.cpu().numpy(),confidence=u.cpu().numpy())
        if j%10==0:print('estimated',j+1,round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':infer([a for a in sys.argv[1:]if not a.startswith('--')],'--probe'in sys.argv)

