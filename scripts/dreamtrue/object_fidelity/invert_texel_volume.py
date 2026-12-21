"""Fit the frozen volume to the single input image, using a learned foreground mask.
The method has no access to any other frame or to ground-truth scene information.
"""
import torch,math
from torch.nn import functional as F
def ref_loss(rgb,ell,input0):
    mask=ell.float().sigmoid();observed=input0[:,4:5]
    intersection=(mask*observed).sum((1,2,3))
    dice=1.-(2.*intersection+1)/((mask+observed).sum((1,2,3))+1)
    distance=F.smooth_l1_loss(rgb,input0[:,:3],beta=.026,reduction='none').mean(1,keepdim=True)
    value=(distance*observed).sum((1,2,3))/observed.sum((1,2,3)).clamp_min(1.)
    mixed=((rgb-.86)*mask-(input0[:,:3]-.86)*observed).abs().mean(1,True)
    difference=mixed.sum((1,2,3))/observed.sum((1,2,3)).clamp_min(1.)
    return 1.18*dice+.9*value+1.7*difference
def tilt(vision,radians):
    co,si=radians.cos(),radians.sin()
    z=torch.zeros_like(co)
    p=torch.stack([co,-si,z,si,co,z,z,z,z+1.],1).reshape(-1,3,3)
    return vision[None]@p@vision.T
def plane(model,code):
    return (model.base+code@model.planes).view(-1,3,model.channels,model.size,model.size)
@torch.enable_grad()
def fit_one(model,first,top,Q,step=52):
    # No neural weights are updated. Only these per-image coefficients are fitted.
    assert len(first)==1 and not model.training and not any(t.requires_grad for t in model.parameters())
    Q=Q.reshape(1,3).float()
    with torch.no_grad():
        _,old,ori,shift=model.represent(first,top,Q)
    devices=old.device
    initial=old.new_tensor([0.,-20.,20.,-50.,50.,90.,-90.,180.])*math.pi/180
    n=len(initial);copy=lambda t:t.expand(n,*t.shape[1:]).clone()
    inputs=copy(first); locations=copy(top)
    pose=torch.cat([Q,Q,torch.eye(3,device=devices).reshape(1,9),Q[:,:1]*0.],1).expand(n,-1)
    ids=copy(old).requires_grad_();d=copy(shift).requires_grad_();theta=initial.clone().requires_grad_()
    opt=torch.optim.Adam([{'params':[ids],'lr':.038},{'params':[theta],'lr':.042},{'params':[d],'lr':.0016}],fused=True)
    best=old.new_full((1,),float('inf'));chosen=[]
    for k in range(step):
        opt.zero_grad(set_to_none=True)
        scale=.18+.82*math.cos(math.pi*.5*k/step)**1.7
        for g,s in zip(opt.param_groups,(.038,.042,.0016)):g['lr']=scale*s
        yaw=tilt(model.cam,theta)@ori
        vol=plane(model,ids)
        # Keep the optimisation and its objective in the deployment path independent of every evaluator.
        with torch.autocast('cuda',torch.bfloat16):
            rgb,ell,*_=model.render(vol,ids,pose,locations,yaw,d,1.)
        pure=ref_loss(rgb,ell,inputs)
        loss=pure+.26*(ids-old).square().mean(1)+630.*(d-shift).square().sum(1)+.012*(1.-theta.cos())
        with torch.no_grad():
            if k==0:initial_loss=pure[0].clone()
            ix=loss.argmin().view(1)
            value=loss[ix]
            options=[v.detach()[ix]for v in [ids,yaw,d,pure]]
            if not chosen:chosen=options
            else:chosen=[torch.where(value<best,a,b)for a,b in zip(options,chosen)]
            best=torch.minimum(best,value)
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            ids.clamp_(-1.3,1.3)
            d.clamp_(-.023,.023)
    return (*chosen[:3],torch.stack([initial_loss,chosen[3][0]]))

