"""Appearance in an object frame learned directly from a single RGB observation.
The forward path receives no masks except the image model's own initial segmentation.
Object orientation and scale are estimated. No commands are routed by task name.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from texel_canonical import lift,cat,chw,hwc,gradients
from common import E
def rotation(a):
    x,y=a.float().chunk(2,1)
    x=F.normalize(x,dim=1)
    z=F.normalize(torch.linalg.cross(x,y,dim=1),dim=1)
    y=torch.linalg.cross(z,x,dim=1)
    return torch.stack([x,y,z],-1)
class CameraVolume(nn.Module):
    def __init__(self,direct=True):
        super().__init__()
        self.size=80;self.channels=8;self.dim=36;self.direct=direct
        self.code=nn.Sequential(nn.PixelUnshuffle(2),conv(9*4,48,1),stage(48,2),conv(48,80,3,2),stage(80,2),
            conv(80,128,3,2),stage(128,2),conv(128,160,3,2),stage(160,2),conv(160,192,3,2),nn.Flatten(),
            nn.Linear(192*4*4,256),nn.LayerNorm(256),nn.SiLU())
        self.view=nn.Sequential(nn.Linear(256+3,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,9))
        self.material=nn.Linear(256,self.dim)
        self.planes=nn.Parameter(torch.randn(self.dim,3*self.channels*self.size*self.size)*.06)
        self.base=nn.Parameter(torch.randn(1,3*self.channels*self.size*self.size)*.08)
        self.color=nn.Sequential(nn.Conv2d(24,32,1),nn.SiLU(),nn.Conv2d(32,18,1))
        self.decode=nn.Sequential(conv(17+1+1+2+24,64,1),stage(64,3),nn.Conv2d(64,4*16,3,padding=1),nn.PixelShuffle(2))
        self.project=nn.Linear(self.dim+9,24)
        self.register_buffer('principal',torch.tensor([160.,120.]),persistent=False)
        ar=torch.arange(64,dtype=torch.float)*2.+.5
        self.register_buffer('patch',torch.stack(torch.broadcast_tensors(ar[None,:],ar[:,None]),2)[None],persistent=False)
        self.register_buffer('zs',torch.linspace(-.19,.19,38),persistent=False)
        self.register_buffer('cam',torch.tensor(E[:,:3].copy()),persistent=False)
        self.register_buffer('init',torch.tensor([1.,0.,0.,0.,0.,1.]),persistent=False)
        self.register_buffer('pair',torch.tensor([[0,1],[1,2],[0,2]]),persistent=False)
        nn.init.zeros_(self.view[-1].bias)
        self.view[-1].weight.data.mul_(.08)
    def represent(self,first,top,q):
        # BGR and estimated foreground are the source of both pose and texture.
        m=first[:,4:5].float()
        pts=torch.arange(128,device=first.device,dtype=torch.float32)-63.5
        xy=torch.stack(torch.broadcast_tensors(pts[None,:],pts[:,None]),0)[None].expand(len(q),-1,-1,-1)
        edit=(m-.55)*2.
        in_image=cat((2*first[:,:3]-1)*m,edit,xy/64.,gradients(first[:,:3])*5*m)
        code=self.code(in_image)
        # Calibrate the camera offsets jointly with the appearance using first-view evidence.
        desc=self.view(cat(code,q)).float()
        with torch.autocast('cuda',enabled=False):
            basis=self.cam[None]@rotation(desc[:,:6]+self.init)
        shift=.018*torch.tanh(desc[:,6:9])
        ids=self.material(code).float()
        ids=torch.tanh(ids*.65)
        planes=(self.base.flatten(1)+ids@self.planes.flatten(1)).reshape(-1,3,self.channels,self.size,self.size)
        return planes,ids,basis,shift
    def render(self,plane,ids,pose,origin,basis,shift,influence=.12):
        b=len(pose)
        p,q,v,c=pose.split((3,3,9,1),1)
        r=v.reshape(-1,3,3)
        with torch.autocast('cuda',enabled=False):
            view=r@basis
            pos=p+(r@shift[:,:,None]).squeeze(2)
            v=view.detach()+influence*(view-view.detach())
            center=pos.detach()+influence*(pos-pos.detach())
            uv=self.patch+origin[:,None,None]
            ray=(uv-self.principal)/358.64218
            ray=torch.cat([ray,torch.ones_like(ray[...,:1])],3)
            local=(ray.flatten(1,2)@v).view(b,64,64,3)
            delta=(center[:,None,:]@v).reshape(b,1,1,1,3)
            d=center[:,2,None]+self.zs
            pt=local[:,None]*d[:,:,None,None,None]-delta
            # Three orthogonal feature maps share a canonical coordinate system.
            physical=pt/.185
            grid=physical[...,self.pair].permute(0,4,1,2,3,5).reshape(b*3,-1,64,2)
            f=F.grid_sample(plane.float().flatten(0,1),grid,align_corners=False)
            f=f.reshape(b,-1,64*len(self.zs),64)
        raw=self.color(f).reshape(b,18,-1,64,64).float()
        scores=raw[:,0]
        occupied=(physical.abs()<1.).all(-1)
        scores=torch.where(occupied,scores,torch.ones_like(scores)*-28.)
        alpha=torch.sigmoid(torch.logsumexp(scores,dim=1,keepdim=True)-3.7)
        prob=F.softmax(scores,dim=1)
        feature=(prob[:,None]*raw[:,1:]).sum(2)
        depth=(prob*self.zs[None,:,None,None]).sum(1,keepdim=True)
        code=self.project(cat(ids,v.flatten(1)))[:,:,None,None].expand(-1,-1,64,64)
        rgb=(self.patch+origin[:,None,None]-self.principal)/358.64218
        y=self.decode(cat(feature,alpha,depth*6.,chw(rgb),code)).float()
        ell=F.interpolate(torch.logit(alpha.clamp(.0001,.9999)),scale_factor=2,mode='bilinear',align_corners=False)
        out_depth=F.interpolate(depth,scale_factor=2,mode='bilinear',align_corners=False)
        return (y[:,:3].sigmoid(),ell+y[:,3:4],y[:,4:],out_depth)
    def forward(self,ref,top,pose,origin,influence=.12):
        v,ids,source,off=self.represent(ref,top,pose[:,3:6])
        out=self.render(v,ids,pose,origin,source,off,influence)
        return (*out,source,pose[:,3:6]+off,ids)

