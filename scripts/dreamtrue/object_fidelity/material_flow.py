"""Rigid transport + learned visibility and shading from a single observed reference RGB."""
import torch
from torch import nn
from torch.nn import functional as F
from causal_surface import pointgrid,stack
from net import conv,stage

class MaterialFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('uv',pointgrid(128,128),persistent=False)
        self.register_buffer('z',torch.tensor([-.095,-.052,-.012,.034]),persistent=False)
        self.low=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(21+20+2+2+2+1),80),stage(80,2))
        self.middle=nn.Sequential(conv(80,128,3,2),stage(128,3))
        self.context=nn.Sequential(conv(128,192,3,2),stage(192,3),conv(192,128*4,1),nn.PixelShuffle(2))
        self.render=nn.Sequential(conv(256,128),stage(128,3),conv(128,96*4,1),nn.PixelShuffle(2))
        self.read=nn.Sequential(conv(176,96),stage(96,2),nn.Conv2d(96,14*4,1),nn.PixelShuffle(2))
        self.relight=nn.Sequential(nn.PixelUnshuffle(2),conv(4*(21+5+14),96),stage(96,3),nn.Conv2d(96,4*5,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.read[-2].weight);nn.init.zeros_(self.read[-2].bias)
        nn.init.zeros_(self.relight[-2].weight);nn.init.zeros_(self.relight[-2].bias)
    def points(self,vec):
        top,base,cur,old,spin,quality=vec.split([2,2,3,3,9,1],1)
        b=len(vec)
        with torch.autocast('cuda',enabled=False):
            center=vec.new_tensor([160.,120.])
            pixel=(self.uv.permute(0,2,3,1)+1.)*64.-.5+top[:,None,None]
            ray=torch.cat([(pixel-center)/358.64218,torch.ones_like(pixel[...,:1])],-1)
            z=cur[:,2,None]+self.z[None,:]
            world=ray[:,None]*z[...,None,None,None]-cur[:,None,None,None]
            src=world.flatten(1,3)@spin.reshape(b,3,3)
            src=src.view_as(world)+old[:,None,None,None]
            grid=((src[...,:2]/src[...,2:].clamp_min(.1))*358.64218+center-base[:,None,None,None]+.5)/64.-1.
            disp=(pixel-(cur[:,:2]/cur[:,2:].clamp_min(.1)*358.64218+center)[:,None,None])/48.
        return grid,disp.permute(0,3,1,2).clamp(-3,3)
    def forward(self,x,f,vec):
        b=len(x)
        direct=x[:,18:21]
        grid,rel=self.points(vec)
        samples=F.grid_sample(f,grid.flatten(1,2),mode='bilinear',align_corners=False).view(b,5,4,128,128).flatten(1,2)
        pos=grid[:,:,::1,::1].mean(1).permute(0,3,1,2)
        confidence=vec[:,-1:,None,None].sigmoid().expand(-1,-1,128,128)
        low=self.low(stack(2*x-1.,2*samples-1.,self.uv.expand(b,-1,-1,-1),pos.clamp(-2.,2.),rel,confidence))
        middle=self.middle(low)
        ctx=self.render(stack(self.context(middle),middle))
        h=self.read(stack(low,ctx)).float()
        anchor=(grid*h[:,:4].softmax(1).unsqueeze(-1)).sum(1).permute(0,3,1,2)
        offset=14.*h[:,4:6].tanh()
        texcoord=anchor+offset/64.
        warped=F.grid_sample(f,texcoord.permute(0,2,3,1),mode='bilinear',padding_mode='zeros',align_corners=False)
        y=self.relight(stack(2*x-1.,2*warped-1.,h)).float()
        seg=h[:,6:8]
        rho=h[:,8:9]
        choose=y[:,3:4]+h[:,9:10]
        visible=seg[:,:1].sigmoid()
        region=torch.maximum(F.max_pool2d(x[:,14:15],11,1,5),F.max_pool2d(warped[:,4:5].detach(),7,1,3))
        alpha=(choose-1.25).sigmoid()*visible*rho.sigmoid()*warped[:,3:4]
        colour=.16*h[:,10:13]+.055*y[:,:3]
        pred=direct+region*(alpha*(warped[:,:3]-direct)+colour)
        return pred,(seg,rho,texcoord,offset,warped[:,:3],choose,alpha)

