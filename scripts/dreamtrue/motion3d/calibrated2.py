"""Calibration probe on fixed-camera sequences. No simulator state or video label is an estimator input."""
import torch, torch.nn.functional as F
from torch import Tensor

def grid(a,b,z):
    yy,xx=torch.meshgrid(torch.arange(a,device=z.device),torch.arange(b,device=z.device),indexing='ij')
    return torch.stack((xx,yy),-1).to(z)
def sample(x,uv):
    t,c,h,w=x.shape
    g=uv/x.new_tensor([w-1,h-1])*2.-1.
    p=F.grid_sample(x,g.view(t,-1,1,2),align_corners=True)
    return p[:,:,:,0].permute(0,2,1).reshape(*uv.shape[:-1],c)
def unproject(uv,z,K):
    return torch.cat([(uv-K[:2,2])/K.diag()[:2]*z[...,None],z[...,None]],-1)
def project(p,K):
    return p[...,:2]/p[...,2:]*K.diag()[:2]+K[:2,2]
def wrist_fk(xf,E):
    w=xf[:,:,6,:,3]+.0336*xf[:,:,6,:,0]
    return w@E[:,:3].T+E[:,3]
def robust(values,weights,rad,dim=1):
    m=values.detach().masked_fill(weights.detach()<=0,float('nan')).nanmedian(dim=dim,keepdim=True).values.nan_to_num()
    w=weights/(1+((values.detach()-m)/rad).square())
    return (values*w).sum(dim=dim)/w.sum(dim=dim).clamp_min(1.e-5)
def weighted_center(w,p):
    return torch.einsum('thw,hwd->td',w,p)/w.sum((-2,-1)).clamp_min(1.)[:,None]
def plane_depth(z,mesh,m,K,E):
    t,h,w=z.shape
    p=grid(h,w,z)
    xy=(p-K[:2,2])/K.diag()[:2]
    r=torch.cat([xy,torch.ones_like(xy[:,:,:1])],-1)
    # Known plane and calibrated head camera. z_world = dot(R[:,2], ray*z - translation).
    plane=(.74+(E[:,2]*E[:,3]).sum())/(r@E[:,2])
    support=(p[...,0]>65)&(p[...,0]<255)&(p[...,1]>98)&(p[...,1]<214)
    use=support&(mesh==0)&(m[:,1].detach()<.05)&(z>0)
    scale=(plane/z).masked_fill(~use,float('nan')).flatten(1).nanmedian(1).values
    ok=(use.sum((-2,-1))>1024)&scale.isfinite()
    scale=torch.where(ok,scale,scale[ok].median().nan_to_num(nan=1))
    return z*scale[:,None,None],ok,scale
def corr_patch(im,template,rad):
    # Independent, valid cross correlation for each frame. Unfold only the small neighborhood.
    n=im.size(0)
    return F.conv2d(im[None],template[:,None],groups=n)[0]
def find_hand(rgb,mesh,K,origin,search=22,half=50):
    # Look for the actual dark gripper around the command, including its rim.
    # No center prior in the search area or fallback to the command when not detected.
    n,c,h,w=rgb.shape
    center=project(origin,K)
    idx=center.round()
    grid0=grid(2*half+1,2*half+1,mesh)-half
    pts=idx[:,None,None]+grid0
    local=sample(mesh[:,None],pts)[...,0]
    in_image=(pts[...,0]>=0)&(pts[...,0]<w)&(pts[...,1]>=0)&(pts[...,1]<h)
    a=local>0
    body=a&((local-origin[:,2,None,None]).abs()<.112)
    ring=F.max_pool2d(body.float()[:,None],15,1,7)[:,0].bool()&~a
    b=body.float()*in_image
    bg=ring.float()*in_image
    pos=(b.sum((1,2))>240)&(bg.sum((1,2))>120)&(center[:,0]>3)&(center[:,0]<w-3)&(center[:,1]>3)&(center[:,1]<h-3)
    def norm(t):return t/t.sum((1,2),keepdim=True).clamp_min(1.)
    rad=search+half
    large=idx[:,None,None]+grid(2*rad+1,2*rad+1,mesh)-rad
    intensity=rgb.amax(1)*.65+rgb.mean(1)*.35
    dark=sample(torch.sigmoid((.43-intensity)*14)[:,None],large)[...,0]
    # Compare the same support at the image border for every candidate.
    inbounds=((large[...,0]>=0)&(large[...,0]<w)&(large[...,1]>=0)&(large[...,1]<h)).float()
    def corr(area):
        filt=norm(area)
        opp=corr_patch(inbounds,filt,search)
        part=corr_patch(dark,filt,search)
        return part/opp.clamp_min(.65)
    inner=corr(b)
    border=corr(bg)
    # Exclude image padding at every position, align the two sides of visible silhouette edges.
    def erode(x):return -F.max_pool2d(-x[:,None],5,1,2)[:,0]
    rim1=b*(erode(a.float())<.5)
    rim0=bg*(erode((~body).float())<.5)
    edge=corr(rim1)-corr(rim0)
    score=.35*(inner-border)+.65*edge-(1-corr_patch(inbounds,norm(bg),search)).clamp_min(0)*.12
    yy=grid(2*search+1,2*search+1,mesh)-search
    best=score.detach().flatten(1).argmax(-1)
    xy=yy.flatten(0,1)[best]
    near=((yy-xy[:,None,None]).square().sum(-1)<16.)
    sm=(score*34).masked_fill(~near,-1.e3).flatten(1).softmax(-1)
    shift=sm @ yy.flatten(0,1)
    strength=(score.flatten(1)*sm).sum(1)
    valid=pos&(strength>.15)&(shift.abs().amax(-1)<search-.35)
    coord=center+shift
    return coord,valid,strength,shift,body,local,pts
def measure_hand(rgb,z,mesh,K,origin):
    uv,valid,strength,shift,body,local,pts=find_hand(rgb,mesh,K,origin)
    # Estimate apparent image scale against the projected surface at each wrist.
    center=project(origin,K)
    scales=torch.linspace(.82,1.18,19,device=z.device)
    dxy=(pts-center[:,None,None])[:,::2,::2]
    probes=uv[:,None,None,None]+dxy[:,None]*scales[None,:,None,None,None]
    dark=sample(torch.sigmoid((.43-(.65*rgb.amax(1)+.35*rgb.mean(1)))*14)[:,None],probes)[...,0]
    vx,vy=probes.unbind(-1)
    inside=(vx>=0)&(vx<319)&(vy>=0)&(vy<239)
    ring=F.max_pool2d(body.float()[:,None],13,1,6)[:,0].bool()&(local==0)
    def avg(region):
        w=(inside & region[:,None,::2,::2]).float()
        return (dark*w).sum((-2,-1))/w.sum((-2,-1)).clamp_min(1.)
    def dilate(x):return F.max_pool2d(x.float()[:,None],7,1,3)[:,0]>.5
    rim1=body&dilate(local==0)
    rim0=ring&dilate(body)
    contrast=.45*(avg(body)-avg(ring))+.55*(avg(rim1)-avg(rim0))
    strength=contrast.max(1).values
    mag=(contrast*29).softmax(dim=-1)@scales
    grasp_z=origin[:,2]/mag
    return dict(uv=uv,z=grasp_z,ok=valid&(strength>.15),strength=strength,shift=shift,mag=mag)
def measure_object(m,z,mesh,K):
    t,h,w=z.shape
    p=grid(h,w,z)
    visible,full=m.unbind(1)
    w0=full.square()
    pos=weighted_center(w0,p)
    # Limit the leverage of a disconnected blob on the opposite side of the frame.
    dist=(p-pos.detach()[:,None,None]).square().sum(-1)
    radius=(w0.sum((1,2))*.9).clamp_min(225)
    pos=weighted_center(w0/(1+(dist/radius[:,None,None]).square()),p)
    fg=(visible.detach()>.35)&(full.detach()>.25)&(mesh==0)
    cert=visible.square()*fg
    center=robust(z.flatten(1),cert.flatten(1),.02)
    area=w0.sum((1,2))
    frac=cert.sum((1,2))/area.clamp_min(1)
    ok=(area>28)&(fg.sum((1,2))>16)&(frac>.09)&(center>.2)
    # If projected area and silhouette center are stable, distrust changes in single-view depth.
    # Anchor only to frames in the same clip. Never consult state labels.
    p0=ok.float().argmax()
    radius=(pos-pos[p0]).norm(dim=1)
    change=.5*torch.log(area.clamp_min(1.)/area[p0].clamp_min(1.))
    dynamic=(radius/5.).square()+(change/.08).square()
    trust=(1.-torch.exp(-dynamic*.8)).detach()
    center=center[p0]+(center-center[p0])*trust
    return dict(uv=pos,z=center,ok=ok,frac=frac,area=area)
def estimate(rgb,z,mesh,m,K,E,xf):
    wrist=wrist_fk(xf,E)
    zf,has,scale=plane_depth(z,mesh,m,K,E)
    a=measure_object(m,zf,mesh,K)
    hands=[measure_hand(rgb,zf,mesh,K,wrist[:,j]) for j in range(2)]
    all_parts=[a,*hands]
    uv=torch.stack([k['uv'] for k in all_parts],1)
    depth=torch.stack([k['z'] for k in all_parts],1)
    ok=torch.stack([k['ok'] for k in all_parts],1)&has[:,None]
    return dict(uv=uv,z=depth,ok=ok,obj=a,hand=hands,scale=scale,depth=zf)
