"""Both D reward terms on an entire generated clip. Training and evaluation only."""
import os,sys,torch,numpy as np
from torch.utils.checkpoint import checkpoint
from track_full import load_tracker,depth,trans,now,report
from refiner_grad import TrackRefiner3D
import visual_probes as reader
from fusion import infer

def conditioning(row,start=0):
    assert row['split']=='train'
    gt_bgr,first_bgr,render_raw,xf=reader.loadcase(row,start)
    gt=reader.img(gt_bgr[::4,:,:,::-1].copy())
    first=reader.img(first_bgr)
    fk=reader.img(render_raw[::4])
    xf=trans(xf[::4])
    # Same calibrated camera for all six tasks. No moving or hidden-state annotations.
    K=trans([[358.64218,0.,160.],[0.,358.64218,120.],[0.,0.,1.]])
    E=trans([[1.,0.,0.,.032],[0.,-.8,-.6,.45],[0.,.6,-.8,1.35]])
    return gt,(first,fk,K,E,xf)
def observation(models,video,cond):
    net,front,surface=models
    first,fk,K,E,xf=cond
    mesh=fk[:,3]*1.5
    z=depth(front,video)
    def predict_mask(vid):
        return reader.masks(surface,vid[:,[2,1,0]],first,fk)
    m=checkpoint(predict_mask,video,use_reentrant=False,preserve_rng_state=False) if video.requires_grad else predict_mask(video)
    estimate=infer(net,video,z,mesh,m,K,E,xf)
    print('subjects',estimate['ok'].sum(0).tolist(),'queries',len(estimate['seeds']))
    return estimate
def costs(pred,truth):
    keep=pred['ok'] & truth['ok']
    valid=keep[:-1]&keep[1:]
    err=(pred['p']-truth['p']).diff(dim=0)
    obj=valid[:,0]
    rel=obj[:,None] & valid[:,1:]
    move=err[:,0]
    relationship=move[:,None]-err[:,1:]
    # Do not turn tracking failures into stationary objects or bridge gaps.
    def term(x,v):
        return (x.norm(dim=-1)*v).sum()/v.sum().clamp_min(1)
    a=term(move,obj)
    b=term(relationship,rel)
    print('observed adjacent pairs',int(obj.sum()),int(rel.sum()),'object m',float(a.detach()),'relative m',float(b.detach()))
    return a,b,obj,rel
def stack():
    net=load_tracker(False)
    net.Track3D.__class__=TrackRefiner3D
    return net,load_tracker(True),reader.read_model()
def gradient(models,x,gt,cond,mode='both'):
    t=now()
    with torch.no_grad():truth=observation(models,gt,cond)
    report('reference path',t)
    t=now()
    leaf=x.detach().float().contiguous().requires_grad_(True)
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        out=observation(models,leaf,cond)
        a,b,oa,ob=costs(out,truth)
        assert torch.isfinite(a+b) and oa.any() and ob.any()
        report('pred path',t);t=now()
        if mode=='z':
            mask=(oa[:,None]&ob).any(1)
            v=(out['p']-truth['p'])[...,2].diff(dim=0)
            loss=v[:,0].abs()[oa].mean()+(v[:,:1]-v[:,1:]).abs()[ob].mean()
        else:loss={'both':.5*(a+b),'object':a,'relative':b}[mode]
        loss.backward()
    grad=leaf.grad.detach();norms=grad.flatten(1).norm(dim=1)
    print('gradient',mode,float(grad.norm()),int((norms>0).sum()),len(norms),'max pixel derivative',float(grad.abs().max()))
    assert grad.isfinite().all() and grad.norm()>0
    report('reward backward',t)
    return grad
