"""Neural material field in coordinates of the learned photo prior.
Only a point on the camera ray and the camera direction enter the shader.
No per-video features and no simulator catalogue.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from pose_correspondences import coordinate,uvmap
from texel_canonical import chw,hwc,cat,lift
from surface_patches import root
def coord_field(view,camera,P,R,limits):
    # Use both the coarse surface and central-plane projections. The latter are stable
    # on thin faces in which subpixel depth errors would displace the printing.
    alpha=view[:,3:4]
    slant=camera.flatten(2).transpose(1,2)
    look=torch.cat([(slant-slant.new_tensor([159.5,119.5]))/358.64218,torch.ones_like(slant[...,:1])],2)
    z=P[:,2:3,None,None]
    depth=torch.where(alpha>.05,view[:,4:]/alpha.clamp_min(.05),z)
    def points(t):
        return ((look*t-P[:,None])@R)
    box0,box1=limits[:,0:1],limits[:,1:2]
    center=(box0+box1)*.5
    span=(box1-box0).clamp_min(.002)
    local=points(depth.flatten(2).transpose(1,2))
    principal=points(P[:,None,2:])
    ray=look@R
    # Plane coordinates do not depend on the exact coarse density.
    offset=ray*((center-principal)*ray).sum(-1,True)/(ray.square().sum(-1,True)+1.e-6)
    norm=lambda v:(2.*(v-center)/span).clamp(-1.4,1.4).view(len(P),*view.shape[2:],3)
    p=norm(local)
    l=norm(principal+offset)
    d=F.normalize(ray,dim=2).view_as(l)
    return p,l,d,depth-z
class NeuralSurface(nn.Module):
    def __init__(self,style='deferred'):
        super().__init__()
        self.style=style
        w=torch.load(root/'softPhotos_prior.pt',map_location='cpu',weights_only=False)
        n=len(w['bounds'])
        self.register_buffer('limit',w['bounds'].float())
        self.lookup=nn.Parameter(.05*torch.randn(n,3*9,112,112))
        self.tint=nn.Embedding(n,12)
        self.project=nn.Sequential(conv(54+9+3+2+12,64,1),stage(64,1))
        self.camera=nn.Sequential(nn.Linear(12,96),nn.SiLU(),nn.Linear(96,64))
        self.brush=nn.Sequential(conv(64,64,3,2),stage(64,2),conv(64,96,3,2),stage(96,1),lift(96,64),lift(64,32))
        self.paint=nn.Sequential(conv(96,64,1),stage(64,2),nn.Conv2d(64,5,3,padding=1))
        self.paint[-1].weight.data.mul_(.08);self.paint[-1].bias.data.zero_()
    def read(self,k,p0,p1):
        b,h,w,_=p0.shape
        features=self.lookup[k].reshape(3*b,-1,112,112)
        uv=torch.cat([p0,p1],1)
        grid=torch.stack([uv[...,[0,1]],uv[...,[1,2]],uv[...,[2,0]]],1)
        value=F.grid_sample(features,grid.flatten(0,1),align_corners=True,padding_mode='zeros')
        return value.reshape(b,3,-1,2,h,w).flatten(1,3)
    def forward(self,coarse,camera,source,P,R):
        with torch.autocast('cuda',enabled=False):
            loc,axis,ray,depth=coord_field(coarse,camera,P,R,self.limit[source])
            col=coarse[:,:3];a=coarse[:,3:4].clamp(0.,1.)
            photo=col+.5*(1.-a)
            light=self.tint(source)[:,:,None,None].expand(-1,-1,*loc.shape[1:3])
            decoration=self.read(source,loc,axis)
            features=cat(decoration,chw(loc),chw(axis),chw(ray),photo*2.-1.,a,depth*12.,light)
            context=cat(R.flatten(1),P)
        x=self.project(features)
        x=x+self.camera(context)[:,:,None,None]
        z=self.paint(cat(x,self.brush(x))).float()
        colour=torch.sigmoid(z[:,:3]+photo.clamp(.08,.92).logit())
        mask=z[:,3:4]+a.clamp(.05,.95).logit()
        quality=z[:,4:5]
        return colour,mask,quality

