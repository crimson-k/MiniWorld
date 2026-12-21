"""Image-plane transport with a robust per-frame direct fit.
An initial observation, a motion estimate and an RGB forecast are the only inputs.
Only the *predicted* mask, arm occlusion and camera calibration are used.
"""
from torch.nn import functional as F
import torch,numpy as np
from common import E
def pool(t,k=5):return F.avg_pool2d(t,k,1,k//2,count_include_pad=False)
def norm(t):return (t.square()+1.e-5).sqrt()
def warp(t,u,v,kind='bilinear'):
    grid=torch.stack([u,v],-1)
    return F.grid_sample(t,(grid-63.5)/64.,align_corners=False,mode=kind,padding_mode='border')
def pixel_field(init,pos,origin,top):
    dev=pos.device
    p,q=pos[:,:3],pos[:,3:6]
    R=pos[:,6:15].view(-1,3,3)
    n0=pos.new_tensor(E[:,2].copy())
    height=init[...,None,None]
    n=(R@n0)
    grid=torch.arange(128,device=dev).float()
    u=(origin[:,0,None,None]+grid[None,None]-159.5)/358.64218
    v=(origin[:,1,None,None]+grid[None,:,None]-119.5)/358.64218
    denom=n[:,0,None,None]*u+n[:,1,None,None]*v+n[:,2,None,None]
    # Intersect rays with a family of local planes parallel to the support at t=0.
    denom=torch.where(denom>=0,denom.clamp_min(.1),denom.clamp_max(-.1))
    w=((n*p).sum(-1)[:,None,None]+height)/denom
    depth=p[:,2,None,None]+(w-p[:,2,None,None]).clamp(-.14,.14)
    candidates=torch.stack([u*depth,v*depth,depth],-1)
    obj=(candidates-p[:,None,None]).reshape(len(p),-1,3)
    back=(obj@R).view_as(candidates)+q[:,None,None]
    tex=358.64218*back[...,:2]/back[...,2:].clamp_min(.18)+pos.new_tensor([159.5,119.5])-top[:,None,None]
    return tex,depth
def inplane(data,photo,top,origin,pos):
    # Select one surface globally; do not splice unrelated patches.
    b=len(data); ref=photo.expand(b,-1,-1,-1)
    m=data[:,3:4];f=data[:,4:5];arm=data[:,11:12]
    lens=data[:,:3]
    support=f.sum((2,3),True).clamp_min(50.)
    best=torch.full_like(support,1e3)
    uv=data.new_zeros((b,128,128,2));z=data.new_zeros((b,1,128,128))
    for h in (.0,.004,.017,.038,.06,-.016,-.04):
        c,d=pixel_field(data.new_full((b,),h),pos,origin,top)
        look=warp(ref,c[...,0],c[...,1])
        s=look[:,4:]
        inter=m*look[:,3:4]
        error=(norm(lens-look[:,:3]).mean(1,True).clamp_max(.32)*inter).sum((2,3),True)/inter.sum((2,3),True).clamp_min(1.)
        delta=(f-s).abs().sum((2,3),True)/(support+s.sum((2,3),True))
        loss=delta+.57*error+abs(h)*.48
        accept=loss<best
        uv=torch.where(accept,c,uv)
        z=torch.where(accept,d[:,None],z)
        best=torch.minimum(best,loss)
    return uv,z,best
def align(ref,base,a,b,obs,mask,align=3):
    # Gauss-Newton with robust feature residuals and a subpixel local translation prior.
    eye=torch.eye(2,device=a.device)
    h=torch.zeros((len(a),2),device=a.device)
    def f(z,k):
        return pool(torch.cat([z[:,:3],z[:,4:]*.6],1),k)
    def grad(v):
        return .5*(F.pad(v[:,:,:,2:]-v[:,:,:,:-2],(1,1,0,0))),.5*F.pad(v[:,:,2:]-v[:,:,:-2],(0,0,1,1))
    for k,scale in [(5,1.6),(3,1.25),(3,.9),(1,.7)][:align]:
        y=f(obs,k)
        target=f(ref,k)
        dx,dy=grad(target)
        t=warp(torch.cat([target,dx,dy],1),a+h[:,0,None,None],b+h[:,1,None,None])
        z,px,py=t.chunk(3,1)
        err=y-z
        features=torch.stack([px,py],-1).flatten(1,3)
        gain=F.max_pool2d(obs[:,4:5],7,1,3)
        coeff=mask*(gain+.12)/(1.+(err/.085).square())
        J=features.transpose(1,2)*coeff.flatten(1)[:,None]
        A=J@features
        r=J@err.flatten(1)[...,None]
        update=torch.linalg.solve(A+eye*.88,r-.20*h[...,None]).squeeze(-1)
        h=(h+update.clamp(-scale,scale)).clamp(-3.,3.)
    return a+h[:,0,None,None],b+h[:,1,None,None]
def estimate(frame,ref,top,origin,p,method):
    x=frame;initial=ref.expand(len(x),-1,-1,-1)
    orig=origin.float()
    grid,depth,cost=inplane(x,initial,top,orig,p)
    cover=x[:,11:12]
    z=(x[:,12:13]+256*x[:,13:14])*255./32768.
    robot=cover*torch.sigmoid((depth-z+.005)*270.)
    visible=torch.maximum(x[:,3:4],1.-robot)
    a,b=grid[...,0],grid[...,1]
    if method!='geometry':a,b=align(initial,grid,a,b,x[:,:5],visible)
    tex=warp(initial,a,b,'bicubic').clamp(0.,1.)
    donor=tex[:,:3]
    fg=tex[:,3:4];amodal=tex[:,4:5]
    match=x[:,3:4]*fg
    fore=match*visible
    score=(amodal*x[:,4:5]).sum((2,3),True)*2./(amodal+x[:,4:5]).sum((2,3),True).clamp_min(1.)
    original=x[:,:3]
    # Fit the incident illumination using local overlapping pixels. Preserve source pattern contrast.
    delta=(original-donor).clamp(-.25,.25)
    off=(delta*fore).sum((2,3),True)/fore.sum((2,3),True).clamp_min(32.)
    bias=pool(fore*(delta-off),13)/pool(fore,13).clamp_min(.26)
    transferred=(donor+.78*off+.47*bias).clamp(0.,1.)
    diff=(pool(transferred,3)-pool(original,3)).abs().mean(1,True)
    photo=(fore*diff).sum((2,3),True)/fore.sum((2,3),True).clamp_min(20.)
    return transferred,fg,visible,score,photo,diff,depth,torch.stack([a,b],-1)
def compose(frame,tup,mode):
    film,fg,vis,geo,err,delta,_,_=tup
    src=frame[:,:3]
    a=frame[:,3:4]
    area=(fg*vis).sum((2,3),True).clamp_min(1.)
    cert=(fg*vis*a).sum((2,3),True)/area
    safe=((geo-.66)/.20).clamp(0.,1.)*((cert-.57)/.30).clamp(0.,1.)*((.145-err)/.092).clamp(0.,1.)
    local=(1.-pool(delta,9)/.23).clamp(0.,1.)
    valid=vis*torch.minimum(fg,a)*safe
    if mode=='pattern':
        d=film-pool(film,5)
        local=local.clamp_min(.35)
        v=(d-.55*(src-pool(src,5))).clamp(-.22,.22)
        return .93*valid*local*v
    if mode=='solid':
        return .96*valid*local.sqrt()*(film-src)
    if mode=='contrast':
        d=(film-pool(film,3))+.55*(film-pool(film,7))
        return valid*local*(d-.48*(src-pool(src,5))).clamp(-.24,.24)
    raise ValueError(mode)

