"""Fit a dynamic foreground radiance model to labelled FIT views.
Camera pose and local masks only supervise the material parameters when fitting.
"""
from surface_response import *
from prepare_surface_labels import root as cache
from surface_patches import root
from rgb_io import rows,key
import sys,time,numpy as np
def obs(probe):
    with np.load(cache/'observed_lights.npz')as d:
        keys=d['keys'].tolist()
        assert set(keys)==set(map(key,rows('fit')))
        p=torch.from_numpy(d['pose']).cuda()
        seq=torch.from_numpy(d['family']).cuda()
        imgs=torch.from_numpy(d['image']).cuda()
    mat=torch.load(root/'softPhotos_prior.pt',weights_only=False,map_location='cpu')
    assert set(mat['keys'])==set(keys)
    visible=((imgs[...,3]>0).float()).sum((1,2))
    valid=(visible>95)
    n=torch.bincount(seq,weights=valid.float())
    assert n.min()>0
    # Uniform over visual prototypes, with smooth weighting within the class.
    probs=valid.float()/n[seq]
    return (imgs,p,seq,probs,keys),mat
def cols(net,data,batch):
    imgs,p,code,probs,_=data
    k=torch.multinomial(probs,batch,replacement=True)
    y=imgs[k].permute(0,3,1,2).float()/255.
    p=p[k]
    q=code[k]
    draw,alpha,depth=net(q,p[:,:3],p[:,3:12].unflatten(-1,(3,3)),p[:,12:])
    gt,vis,all=y.split([3,1,1],1)
    # Only visible pixels provide colour. Unseen/occluded surfaces can still
    # be constrained by complete silhouette labels on fitting examples.
    robust=lambda x:(x.square()+.004**2).sqrt()
    w=vis*(.8+.2*alpha.detach())
    def mean(y,wt):
        return ((y.mean(1,keepdim=True)*wt).sum((1,2,3))/wt.sum((1,2,3)).clamp_min(16.)).mean()
    mask=(alpha-all).abs().sum((1,2,3))/all.sum((1,2,3)).clamp_min(32.)
    bis=F.avg_pool2d(F.pad(vis,(1,1,1,1)),3,1)
    core=w*(bis>.97)
    err=draw-gt
    rec=mean(robust(err),w)
    detail=mean(robust(err-F.avg_pool2d(err,3,1,1)),core)
    sse=mean(err.square(),w)
    regular=net.reg(q)
    loss=1.30*mask.mean()+4.*rec+3.35*detail+2.5*sse+.015*regular
    if net.illum:loss=loss+.004*net.light[q].square().mean()
    return loss,[mask.mean(),rec,detail,sse.sqrt(),regular]
def run(tag,mode,n,total,batch,probe):
    torch.set_num_threads(1);torch.manual_seed(41357)
    torch.set_float32_matmul_precision('highest')
    ds,grid=obs(probe)
    net=SurfaceResponse(len(grid['volume']),n,mode=='lit').cuda()
    src=torch.load(root/'pointFine_14600.pt',map_location='cpu',weights_only=False)
    assert set(src['keys'])==set(ds[-1])
    status=net.load_state_dict(src['model'],strict=False)
    assert set(status.missing_keys)=={'geometry','probe'} and not status.unexpected_keys
    lr=[.018,.047,.046,.011,.022,.016]
    opt=torch.optim.Adam([dict(params=[x],lr=y)for x,y in zip((net.p,net.c,net.d,net.light,net.geometry,net.probe),lr)],fused=True)
    t=time.monotonic()
    for i in range(1,total+1):
        f=.105+.895*math.cos((i-1)/total*math.pi*.5)**2
        for j,v in enumerate(opt.param_groups):
            v['lr']=f*lr[j]*(.32 if j==0 and i<=150 else 1.)
        opt.zero_grad(set_to_none=True)
        loss,aux=cols(net,ds,batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (1,6,total) or i%500==0:
            print('step',i,[round(float(t.detach()),6)for t in [loss,*aux]],'seconds',round((time.monotonic()-t)/i,5),'MiB',torch.cuda.max_memory_reserved()//1048576)
        if (i==total//2 and not probe) or i==total:
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:
                torch.save(dict(model=net.state_dict(),keys=ds[-1],mode=mode,points=n,steps=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]),'--probe'in sys.argv)

