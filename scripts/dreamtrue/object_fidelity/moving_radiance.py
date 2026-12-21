"""Learned moving point colours in a canonical object frame.

The support is inferred from training photographs. Geometry and colour are new
parameters, not meshes. For rendering, the code and 6D trajectory come from RGB
and command predictors. Positions in mm parameterization keep the optimizer stable.
An isotropic 2D Gaussian with a differentiable soft z-buffer is used here; this
is not the official full 3DGS CUDA rasterizer.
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
    d2=(df*df).sum(-1)
    angles=sig[...,None]
    f=torch.exp(-.5*d2/angles.square())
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
class MovingRadiance(nn.Module):
    def __init__(self,groups=24,n=8192,illum=True):
        super().__init__()
        self.groups=groups;self.n=n;self.illum=illum
        self.p=nn.Parameter(torch.zeros(groups,n,3))
        self.c=nn.Parameter(torch.zeros(groups,n,3))
        self.d=nn.Parameter(torch.zeros(groups,n,2))
        self.light=nn.Parameter(torch.zeros(groups,n,3,6))
        self.register_buffer('initial',torch.zeros_like(self.p))
        self.register_buffer('scale',torch.ones(groups))
    @torch.no_grad()
    def seed(self,matter):
        cube=matter['volume'].cuda().float();bounds=matter['bounds'].cuda().float()
        density=F.softplus(cube[:,0:1])
        inside=(density*1.9).clamp(0,1)
        near=1.+F.max_pool3d(-inside,5,1,2)
        mass=density.clamp(0,1.7)*(.077+near*near)
        mass=mass.flatten(1)
        u=torch.multinomial(mass,self.n,replacement=False)
        d=cube.shape[-1]
        grid=torch.stack([u%d,(u//d)%d,u//(d*d)],-1)
        r=grid.float()+(torch.rand_like(grid.float())-.5)*.76
        p=bounds[:,0,None]+(bounds[:,1,None]-bounds[:,0,None])*r/(d-1.)
        albedo=cube[:,1:].flatten(2).gather(2,u[:,None].expand(-1,3,-1)).transpose(1,2)
        self.p.copy_(p*1000.)
        self.c.copy_(albedo)
        self.initial.copy_(self.p)
        l=(bounds[:,1]-bounds[:,0]).sort(-1).values
        q=((l[:,1]*l[:,2])/self.n).sqrt()*1000.
        self.scale.copy_(q.clamp(.40,2.4))
        self.d[:,:,0].copy_(torch.zeros_like(self.d[:,:,0])+.7)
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
        albedo=color.sigmoid()
        w,a,scatter=rgb(xy,amplitude,xyz,sigma,side)
        def read(x):return scatter(w*x[...,None]).view(len(p),1,side,side)
        z=read(xyz[...,2])
        layers=torch.cat([read(t)for t in albedo.unbind(2)],1)
        return layers,a,z
    def reg(self,g):
        return ((self.p[g]-self.initial[g]).abs()-.65).clamp_min(0.).mean()

