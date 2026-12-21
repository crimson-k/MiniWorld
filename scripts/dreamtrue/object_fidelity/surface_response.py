"""Learn per-point tangents and angular appearance from the fitting photographs.
The camera and initial appearance prototypes are fixed across all forecast groups.
Foreshortening changes the screen footprint instead of inflating every direction.
"""
import torch,math
from torch import nn
import torch.nn.functional as F
def project(x):
    return x[...,:2]/x[...,2:].clamp_min(.1)*358.64218+x.new_tensor([159.5,119.5])
def rgb(rays,power,xyz,sig,side=128):
    # xyz coordinates already in camera frame. Relative pixel centers are in 'rays'.
    B,N,_=xyz.shape
    z=xyz[...,2]
    x,y=rays.unbind(-1)
    lower=rays.detach().floor()-1
    k=xyz.new_tensor([(i,j)for i in range(4)for j in range(4)])
    coords=lower[:,:,None]+k
    df=coords-rays[:,:,None]
    a,b,c=sig.unbind(-1)
    u,v=df.unbind(-1)
    mahal=a[...,None]*u*u+2.*b[...,None]*u*v+c[...,None]*v*v
    f=torch.exp(-.5*mahal.clamp_min(0.))
    ox,oy=coords.long().unbind(-1)
    valid=(ox>=0)&(oy>=0)&(ox<side)&(oy<side)&(z[...,None]>.08)
    offset=(ox+oy*side).clamp(0,side*side-1)
    offset=(offset+torch.arange(B,device=z.device)[:,None,None]*(side*side)).flatten()
    v=valid*f*power[...,None]
    reduction=lambda c:torch.zeros(B*side*side,device=z.device).scatter_add_(0,offset,c.flatten())
    # A hard min only selects the numerical centre of the exponential; it does
    # not define the output colour or the predicted surface coverage.
    with torch.no_grad():
        zbuf=torch.full((B*side*side,),5.,device=z.device)
        zbuf.scatter_reduce_(0,offset,torch.where(v>.022,z[...,None],5.).flatten(),reduce='amin')
        base=zbuf[offset].view_as(v)
    a=reduction(v)
    presence=1.-torch.exp(-a)
    depth=(z[...,None]-base)
    front=v*torch.exp((-depth/.006).clamp(-22.,1.))
    total=reduction(front)
    w=front/total[offset].view_as(front).clamp_min(.00002)
    return w,presence.reshape(B,1,side,side),reduction
class SurfaceResponse(nn.Module):
    def __init__(self,groups=24,n=8192,illum=True):
        super().__init__()
        self.groups=groups;self.n=n;self.illum=illum
        self.p=nn.Parameter(torch.zeros(groups,n,3))
        self.c=nn.Parameter(torch.zeros(groups,n,3))
        self.d=nn.Parameter(torch.zeros(groups,n,2))
        self.light=nn.Parameter(torch.zeros(groups,n,3,6))
        self.register_buffer('initial',torch.zeros_like(self.p))
        self.register_buffer('scale',torch.ones(groups))
        # Parameterize the anisotropy as a Cholesky factor in canonical coordinates.
        self.geometry=nn.Parameter(torch.zeros(groups,n,6))
        self.probe=nn.Parameter(torch.zeros(groups,n,3,10))
        self.mip=.25
    def frame(self,idx,R,xyz,isotropic):
        with torch.autocast('cuda',enabled=False):
            X=xyz[...,:2]/xyz[...,2:3].clamp_min(.12)
            # Jacobian times R, without the global focal (already absorbed into radius).
            u=R[:,None,0]-R[:,None,2]*X[...,:1]
            v=R[:,None,1]-R[:,None,2]*X[...,1:]
            pars=self.geometry[idx].tanh()
            diag=(pars[...,:3]*1.15).exp()
            drift=pars[...,3:]*1.05
            def proj(q):
                return q*diag+torch.stack((q[...,1]*drift[...,0]+q[...,2]*drift[...,1],q[...,2]*drift[...,2],q[...,2]*0.),-1)
            qu=proj(u);qv=proj(v)
            radius=(isotropic.square()-self.mip**2).clamp_min(.024)
            a=(qu*qu).sum(-1)*radius+self.mip**2
            b=(qu*qv).sum(-1)*radius
            c=(qv*qv).sum(-1)*radius+self.mip**2
            det=(a*c-b.square()).clamp_min(self.mip**4)
            # Clip isotropic support only outside the rasterized footprint.
            factor=(det/.079).clamp_min(1.).rsqrt()*.65+.35
            return torch.stack([c,-b,a],-1)/det[...,None],factor
    def forward(self,idx,p,R,origin,side=128):
        pix=self.p[idx]*.001
        delta=pix@R.transpose(1,2)
        xyz=delta+p[:,None]
        xy=project(xyz)-origin[:,None]
        ds=self.d[idx]
        amplitude=F.softplus(ds[...,0]).clamp_max(8.)
        sigma=(.32+.43*torch.sigmoid(ds[...,1])*self.scale[idx,None])
        sigma=(sigma*torch.sqrt(.59/xyz[...,2].clamp_min(.17))).clamp(.27,1.04)
        color=self.c[idx]
        if self.illum:
            center=F.normalize((-p[:,None]@R)[:,0],dim=-1)
            # In the camera frame the ambient light source is stable; its
            # direction changes in material coordinates when the object turns.
            orient=R[:,2]
            term=torch.cat([center,orient],1)
            color=color+(self.light[idx]*term[:,None,None]).sum(-1)
        if self.illum:
            U,V,W=center.unbind(1)
            direction=torch.stack([U*V,V*W,U*W,U.square()-V.square(),W.square()-.3,U*V*W,orient[:,0]*orient[:,1],orient[:,0]*orient[:,2],orient[:,1]*orient[:,2],(p[:,2]-.60)],1)
            color=color+(self.probe[idx]*direction[:,None,None]).sum(-1)
        albedo=color.sigmoid()
        kernel,correction=self.frame(idx,R,xyz,sigma)
        w,a,scatter=rgb(xy,amplitude*correction,xyz,kernel,side)
        def read(x):return scatter(w*x[...,None]).view(len(p),1,side,side)
        z=read(xyz[...,2])
        layers=torch.cat([read(t)for t in albedo.unbind(2)],1)
        return layers,a,z
    def reg(self,g):
        return ((self.p[g]-self.initial[g]).abs()-.95).clamp_min(0.).mean()+.08*self.geometry[g].square().mean()+.28*self.probe[g].square().mean()

def load(tag):
    from surface_patches import root
    from rgb_io import rows,key
    d=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(d['keys'])==set(map(key,rows('fit')))
    module=SurfaceResponse(n=d['points'],illum=d['mode']=='lit').cuda().eval()
    module.load_state_dict(d['model'])
    return module.requires_grad_(False)

