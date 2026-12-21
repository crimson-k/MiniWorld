"""Single-view layered point renderer for agent-centric object fidelity, using predicted poses only.
Depth is learned with train-set visual hull supervision. All views use the same reference texture.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import stage,conv
from causal_surface import stack,pointgrid
from read_visible_view import xy

def Up(n,m):
    return nn.Sequential(nn.Conv2d(n,4*m,3,padding=1),nn.PixelShuffle(2),stage(m,1))
def smooth(x,k=5):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def make_tower(c):
    return nn.Sequential(nn.PixelUnshuffle(2),conv(c*4,56,1),stage(56,2))
class MaterialPoints(nn.Module):
    def __init__(self,volume):
        super().__init__()
        self.volume=volume
        self.encode=make_tower(7)
        self.hull=nn.Sequential(conv(56,80,3,2),stage(80,2),conv(80,112,3,2),stage(112,2),Up(112,80),Up(80,48))
        self.sites=nn.Sequential(conv(104,80,1),stage(80,2),nn.Conv2d(80,4*18,3,padding=1),nn.PixelShuffle(2))
        self.color=nn.Sequential(conv(15,56,1),stage(56,2),nn.Conv2d(56,3,1))
        self.observe=make_tower(20)
        self.match=nn.Sequential(conv(4*17+56,80,1),stage(80,2),conv(80,112,3,2),stage(112,2),
                                 conv(112,144,3,2),stage(144,2),Up(144,112),Up(112,64))
        self.reflow=nn.Sequential(conv(64+56,72,1),stage(72,2),nn.Conv2d(72,4*9,3,padding=1),nn.PixelShuffle(2))
        self.detail=nn.Sequential(conv(64+56+4*15,88,1),stage(88,3),nn.Conv2d(88,4*7,3,padding=1),nn.PixelShuffle(2))
        self.register_buffer('grid',pointgrid(128,128),persistent=False)
        self.register_buffer('pp',torch.tensor([160.,120.]),persistent=False)
        self.register_buffer('cell',torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]),persistent=False)
        self.register_buffer('pix',(self.grid+1.)*64.-.5,persistent=False)
        for head in [self.sites,self.reflow,self.detail]:
            head[-2].weight.data.mul_(.1)
            nn.init.zeros_(head[-2].bias)
    def geometry(self,ref,top,state):
        b=len(ref)
        im=stack(2*ref-1,self.grid.expand(b,-1,-1,-1))
        lo=self.encode(im)
        h=self.sites(stack(lo,self.hull(lo))).float()
        mask=ref[:,4:]
        # At a point seen in frame 0, preserve its observed appearance.
        # Texture on the unobserved side is a neural prediction, never an asset query.
        front=.16*torch.tanh(h[:,0:1]-.23)
        thick=.30*torch.sigmoid(h[:,1:2]-1.10)
        dep=torch.cat([front,front+thick],1)
        view=state[:,6:15].reshape(b,3,3)[:,2,:,None,None].expand(-1,-1,128,128)
        back=self.color(stack(h[:,6:],view)).float().sigmoid()
        return dep,mask,h,back
    def splat(self,ref,top,state,origin,parts):
        depth,mask,h,back=parts
        b=len(ref)
        c,base,rot,confidence=state.split([3,3,9,1],1)
        # Optional flat prior control. All other layers and losses are identical.
        if not self.volume:depth=depth*0.
        seed=self.pix+top[:,:,None,None]
        norm=(seed-self.pp[None,:,None,None])/358.64218
        rays=torch.cat([norm,torch.ones_like(norm[:,:1])],1)
        xyz=rays[:,None]*(base[:,None,2:,None,None]+depth[:,:,None])-base[:,None,:,None,None]
        pts=(xyz.transpose(1,2).flatten(2).transpose(1,2)@rot.reshape(b,3,3).transpose(1,2))+c[:,None,:]
        loc=xy(pts)-origin[:,None,:]
        start=loc.floor()
        ij=start[:,:,None]+self.cell
        valid=((ij>=0)&(ij<128)).all(-1)
        weight=(1-(loc[:,:,None]-ij).abs()).clamp(0.,1.).prod(-1)*valid
        idx=(ij[:,:,:,1].long()*128+ij[:,:,:,0].long()).clamp(0,128*128-1)
        dens=mask*(.25+1.50*torch.sigmoid(h[:,2:4]))
        zrel=pts[:,:,2]-c[:,None,2]
        frontality=(-zrel*29.+h[:,4:6].flatten(1)*.35).clamp(-6.,6.).exp()
        fronts=ref[:,:3]
        src=torch.stack([fronts,back],1)
        both=torch.cat([src,4*(src-smooth(src.flatten(0,1)).reshape_as(src)),h[:,6:].view(b,2,6,128,128),
                        self.grid.expand(b,-1,-1,-1)[:,None].expand(-1,2,-1,-1,-1),
                        torch.cat([torch.ones_like(mask),torch.zeros_like(mask)],1)[:,:,None]],2)
        features=both.permute(0,1,3,4,2).reshape(b,-1,15)
        mass=dens.flatten(1)
        shaded=mass*frontality
        d=torch.cat([features*shaded[...,None],shaded[...,None],mass[...,None]],2)
        # Differentiable bilinear splatting with depth ordering.
        accum=d.new_zeros((b,128**2,17))
        for j in range(4):
            at=idx[:,:,j,None].expand(-1,-1,17)
            accum.scatter_add_(1,at,d*weight[:,:,j,None])
        z=accum.transpose(1,2).reshape(b,17,128,128)
        support=-torch.expm1(-2.5*z[:,16:17])
        s=z[:,:15]/z[:,15:16].clamp_min(.0001)
        visible=s[:,14:15]*support
        conf=confidence.sigmoid()[:,:,None,None].expand(-1,-1,128,128)
        return stack(s[:,:14]*support,visible,support,conf)
    def forward(self,x,ref,top,pose,origin):
        b=len(x)
        geom=self.geometry(ref,top,pose)
        with torch.autocast('cuda',enabled=False):
            surf=self.splat(ref,top,pose,origin,geom)
        a=self.observe(stack(x*2.-1,self.grid.expand(b,-1,-1,-1)))
        h=self.match(stack(a,F.pixel_unshuffle(surf,2)))
        z=self.reflow(stack(h,a)).float()
        with torch.autocast('cuda',enabled=False):
            offset=z[:,:2].tanh()*8.
            grid=self.grid.permute(0,2,3,1)+offset.permute(0,2,3,1)/64.
            moved=F.grid_sample(surf,grid,align_corners=False)
            support=moved[:,15:16]
            align=moved[:,12:14]/support.clamp_min(.002)+.047*z[:,2:4].tanh()
            uv=align.permute(0,2,3,1)
            direct=F.grid_sample(ref[:,:4],uv,align_corners=False)
            fine=direct[:,:3]-smooth(direct[:,:3])
        material=stack(moved[:,:6],moved[:,14:],direct[:,:3],fine*4.)
        v=self.detail(stack(h,a,F.pixel_unshuffle(material,2))).float()
        vis=z[:,4:5]+torch.logit(x[:,3:4].clamp(.01,.99))
        amodal=z[:,5:6]+torch.logit(x[:,4:5].clamp(.01,.99))
        # Foreground order matters: points behind a visible gripper should stay covered.
        covered=vis.sigmoid()
        permit=moved[:,14:15]*covered*direct[:,3:]*z[:,6:7].sigmoid()
        stable=z[:,7:8].sigmoid()*permit
        shading=1.+.3*v[:,3:4].tanh()
        coarse=moved[:,:3]-x[:,:3]*support
        energy=x[:,:3]-smooth(x[:,:3])
        support_area=(F.max_pool2d(amodal.sigmoid(),11,1,5)+F.max_pool2d(support,9,1,4)).clamp(0.,1.)
        y=x[:,:3]+.05*support_area*v[:,:3]+.3*v[:,4:5].tanh()*covered*energy
        y=y+stable*(shading*fine-energy)+.44*covered*torch.sigmoid(v[:,5:6]-2.)*coarse
        inside=F.max_pool2d(x[:,4:5],17,1,8)
        return y,torch.cat([vis,amodal],1),align,geom[0],surf[:,15:16],permit,offset,direct

