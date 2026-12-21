"""Estimate an object's motion using local correspondence and a damped 6D pose solve.
The rendering prior has learned appearance parameters inferred from the single first observation.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from detect_photo_shape import VisualPrior,coordinate
from register_forecast import fix,spin
from texel_canonical import gradients,cat
from read_visible_view import xy,unproject
from common import E
def location(p):
    return p[:,:3],p[:,3:6],p[:,6:15].view(-1,3,3)
def center(p,q):
    a,b,r=location(p)
    return torch.cat([a+(r@(q-b)[:,:,None]).squeeze(-1),q,p[:,6:]],1)
@torch.no_grad()
def preview(field,p,origin,first,side=64):
    idx,basis,reliability=first
    t,_,R=location(p)
    uv=coordinate(side,128,p.device)[None]+origin[:,None]
    draw=field.render(idx,t,R@basis,uv,64)
    return draw.view(-1,side,side,5).permute(0,3,1,2)
def uvmap(points):
    return (points[...,:2]/points[...,2:].clamp_min(.08))*358.64218+points.new_tensor([159.5,119.5])
def jacobian(p,origin,render):
    t,_,R=location(p)
    uv=coordinate(32,128,p.device)[None]+origin[:,None]
    ad=F.avg_pool2d(render[:,3:5],2,2).flatten(2)
    a=ad[:,0]
    depth=torch.where(a>.012,ad[:,1]/a.clamp_min(.012),t[:,2:3])
    ray=torch.cat([(uv-uv.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(uv[...,:1])],2)
    pt=depth[...,None]*ray
    offset=pt-t[:,None]
    rdot=-spin(offset.reshape(-1,3)).reshape(len(t),-1,3,3)*.10
    A=p.new_zeros(len(t),3,3)
    A[:,0,0]=t[:,2]*5./358.64218
    A[:,1,1]=t[:,2]*5./358.64218
    A[:,:,2]=t/t[:,2:].clamp_min(.1)*.014
    delta=torch.cat([A[:,None].expand_as(rdot),rdot],3)
    J=(delta[:,:,:2]-ray[:,:,:2,None]*delta[:,:,2:])*(358.64218/depth.clamp_min(.1))[:,:,None,None]
    return J,a,uv,offset@R
def solve(J,scores,flow,prior,trust,scale):
    batch=J.shape[0]
    # Coordinates in pixels. The transform about the centre uses the object's physical scale.
    weight=scores[...,None,None]/(scores.sum(1)[:,None,None,None]+.1)
    WJ=weight*J
    A=WJ.flatten(1,2).transpose(1,2)@J.flatten(1,2)
    b=(WJ*flow[...,None]).sum((1,2))
    normal=F.softplus(trust)*prior.new_tensor([3.,3.,1.6,1.5,1.5,1.5])+.24
    u=torch.linalg.solve(A+torch.diag_embed(normal),b+prior*normal)
    return (u/scale).clamp(-3.,3.)*scale
def guidance(arm,p):
    near=p[:,:3].detach()[:,None]-arm[:,:,:3]
    basis=arm[:,:,3:12].view(-1,2,3,3)
    intrinsic=(near[:,:,None]@basis).squeeze(2)
    return torch.cat([near*8.,intrinsic*14.,arm],2).flatten(1)
class PoseFit(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        def image(n):
            return nn.Sequential(conv(n,48),stage(48,1),conv(48,64,3,2),stage(64,2))
        self.image=image(27+3+2)
        self.view=image(3+1+1+3+3+2+1)
        self.squeeze=nn.Sequential(conv(2*64+49+5,96,1),stage(96,2))
        self.motion=nn.Sequential(nn.Linear(16+46+4,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96))
        self.inner=nn.Sequential(conv(96,128,3,2),stage(128,2),conv(128,160,3,2),stage(160,2))
        self.dense=nn.Sequential(conv(96+160,96,1),stage(96,2),nn.Conv2d(96,4,3,padding=1))
        self.hidden=nn.Sequential(conv(160,128,3,2),stage(128,1),conv(128,80,1),nn.Flatten())
        self.fuse=nn.Sequential(nn.Linear(80*16+96,240),nn.LayerNorm(240),nn.SiLU(),nn.Linear(240,13))
        for m in [self.dense[-1],self.fuse[-1]]:
            m.weight.data.mul_(.04);nn.init.zeros_(m.bias)
        self.register_buffer('metric',torch.tensor([5.,5.,1.4,.10,.10,.10]),persistent=False)
        self.register_buffer('base',(coordinate(64,128,'cpu')-63.5).T.reshape(1,2,64,64)/64.,persistent=False)
    def forward(self,images,render,p,origin,first,arm,scale):
        with torch.autocast('cuda',enabled=False):
            t,q,r=location(p)
            img=F.avg_pool2d(images,2)
            col,a,d=render.split([3,1,1],1)
            Y=col+.8*(1.-a)
            uv=coordinate(64,128,p.device)[None]+origin[:,None]
            point=torch.cat([(uv-uv.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(uv[...,:1])],2)
            pts=point*d.flatten(2).transpose(1,2)-t[:,None]*a.flatten(2).transpose(1,2)
            local=(pts@r).transpose(1,2).reshape(-1,3,64,64)
            x=self.base.expand(len(p),-1,-1,-1)
            gaze=cat((img-.5)*2.,gradients(img[:,:3])*3.,x)
            z=(img[:,12:13]+img[:,13:14]*256)*(255./32768.)
            cover=img[:,11:12]*torch.sigmoid(125.*(d-z*a))
            view=cat((Y-.5)*2.,a,(d-a*t[:,2:,None,None])*10.,12.*local,gradients(Y)*3.,x,cover)
            g=guidance(arm,p)
            control=cat(p,g,(xy(t)-origin-64.)/64.,first[2][:,None],p[:,:1]*0.+scale)
        f=self.image(gaze);v=self.view(view)
        b,c,h,w=v.shape
        neigh=F.unfold(F.normalize(f.float(),dim=1),7,padding=3).view(b,c,49,h,w)
        cor=(neigh*F.normalize(v.float(),dim=1)[:,:,None]).sum(1)
        feat=self.squeeze(cat(f,v,cor*4.,F.avg_pool2d(cat(a,cover,img[:,3:5],img[:,11:12]),2)))
        context=self.motion(control)
        feat=feat+context[:,:,None,None]
        inner=self.inner(feat)
        out=self.dense(cat(feat,F.interpolate(inner,scale_factor=4,mode='nearest'))).float()
        global_data=self.fuse(cat(self.hidden(inner),context)).float()
        with torch.autocast('cuda',enabled=False):
            delta=out.flatten(2).transpose(1,2)
            flow=delta[:,:,:2]*5.*scale
            J,alpha,uv,local=jacobian(p,origin,render)
            weight=alpha*torch.sigmoid(delta[:,:,2])
            prior=global_data[:,:6].tanh()*2.*scale
            coeff=global_data[:,6:12]
            if self.kind=='rigid':prior=prior*.25;coeff=coeff-2.
            update=solve(J,weight,flow,prior,coeff,scale)
            # [u,v] pixels, depth in centi-metres, three angular offsets in radians.
            next_pose=fix(p,update*self.metric)
            return next_pose,global_data[:,12:],(uv,local,flow,alpha,delta[:,:,2])
def apply(model,field,images,p,origin,first,arm,nsteps=2):
    guesses=[]
    for i in range(nsteps):
        with torch.autocast('cuda',enabled=False):
            p=p.detach()
            draw=preview(field,p,origin,first)
        p,r,info=model(images,draw,p,origin,first,arm,.65**i)
        guesses.append((p,r,info))
    return guesses

