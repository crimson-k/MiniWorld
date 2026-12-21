"""Re-read local surface detail with a learned subpixel shift, never a future image or a target box."""
from surface_memory import SurfaceMemory,avg
from net import conv,stage
from torch import nn
from torch.nn import functional as F
import torch

class FineMemory(SurfaceMemory):
    def __init__(self):
        super().__init__()
        self.move=nn.Sequential(conv(128,64),stage(64,1),nn.Conv2d(64,32,1))
        self.read_detail=nn.Sequential(conv(48,48),stage(48,2),nn.Conv2d(48,16,1))
        for n in (self.read_detail,self.move):
            nn.init.zeros_(n[-1].weight)
            nn.init.zeros_(n[-1].bias)
        q=torch.arange(128)/64.-1+1./128
        yy,xx=torch.meshgrid(q,q,indexing='ij')
        self.register_buffer('grid',torch.stack((xx,yy),-1).unsqueeze(0),persistent=False)

    def forward(self,x,ref,mode='all'):
        curr=x[:,:3]
        vis=x[:,3:4]
        if mode=='off':ref=torch.zeros_like(ref)
        if mode=='first':ref=torch.cat((ref[:,:1],torch.zeros_like(ref[:,1:])),1)
        if mode=='past':ref=torch.cat((torch.zeros_like(ref[:,:1]),ref[:,1:]),1)
        delta=ref[:,:,:3]-curr[:,None]
        valid=ref[:,:,3:4]
        query=torch.cat((x,torch.cat([delta*valid*4,ref[:,:,3:]],2).flatten(1,2)),1)
        h=self.read(F.pixel_unshuffle(query,2).contiguous(memory_format=torch.channels_last))
        m=self.reduce(h)
        u=self.mid(torch.cat((self.low(m),m),1))
        state=torch.cat((u,h),1)
        raw=F.pixel_shuffle(self.high(state).float(),2)
        displacement=F.pixel_shuffle(self.move(state).float(),2)
        disp=avg(displacement,7).tanh().view(len(x)*4,2,128,128)*2.5
        grid=self.grid+disp.permute(0,2,3,1)/64
        ref=F.grid_sample(ref.flatten(0,1),grid,mode='bilinear',padding_mode='border',align_corners=False).unflatten(0,(len(x),4))
        gap=(ref[:,:,:3]-curr[:,None]).abs().mean(2)
        bias=(ref[:,:,3].clamp_min(1e-8)).log()-3.*gap-3.*avg(gap)
        soft=lambda v:torch.cat((v+bias,torch.zeros_like(vis)),1).softmax(1)[:,:4,None]
        lo=soft(raw[:,:4]-.8)
        hi=soft(raw[:,4:8]-.6)
        delta=ref[:,:,:3]-curr[:,None]
        smooth=avg(delta.flatten(0,1)).view_as(delta)
        mid=(lo*smooth).sum(1)
        fine=(hi*(delta-smooth)).sum(1)
        stem=curr-avg(curr,3)
        detail=torch.cat((curr,stem*6,fine*6,mid*6),1)
        extra=F.pixel_shuffle(self.read_detail(F.pixel_unshuffle(detail,2).contiguous(memory_format=torch.channels_last)).float(),2)
        region=F.max_pool2d(vis,7,1,3)
        support=.65*vis+.35*region
        residual=.06*raw[:,8:11]+.045*(raw[:,11:14]-avg(raw[:,11:14],3))
        strength=raw[:,14:15].tanh()
        correction=avg(extra[:,:3],3)
        sharpening=.075*(extra[:,:3]-correction)+.021*correction
        colour=((mid+fine)*(.65+.35*vis)+residual+stem*strength+sharpening)*support
        return (curr+colour).clamp(0,1),hi.squeeze(2),lo.squeeze(2),raw[:,15:16],disp

class Judge(nn.Module):
    """Training only. Compare the distributions of actual local surface patches, not frame identities."""
    def __init__(self):
        super().__init__()
        modules=[]
        for ci,co,s in [(6,32,1),(32,48,2),(48,64,2),(64,96,2),(96,96,1)]:
            layer=nn.Conv2d(ci,co,3,s,1)
            modules.extend((nn.utils.parametrizations.spectral_norm(layer),nn.LeakyReLU(.2)))
        self.net=nn.Sequential(*modules,nn.utils.parametrizations.spectral_norm(nn.Conv2d(96,1,1)))
    def forward(self,x):
        detail=avg(x,5)
        features=torch.cat((x-.5,(x-detail)*5),1)
        return self.net(features.contiguous(memory_format=torch.channels_last)).float()
