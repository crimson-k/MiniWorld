"""Independent adaptive surface filters for RGB video forecasts."""
import torch
from torch import nn
from torch.nn import functional as F
from link_materials import LinkMaterials,stack,conv,stage
def lowpass(x,k=3):return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def bands(x):
    a=lowpass(x)
    b=lowpass(a,5)
    return x-a,a-b
class MaterialFilm(LinkMaterials):
    def __init__(self):
        super().__init__(True)
        self.tones=nn.Sequential(nn.PixelUnshuffle(2),conv((27+12)*4,72,1),stage(72,3),conv(72,64,1),
            nn.Conv2d(64,4*18,3,padding=1),nn.PixelShuffle(2))
        self.tones[-2].weight.data.zero_();nn.init.zeros_(self.tones[-2].bias)
    def forward(self,x,first,cmd,prev,p0,pose,raw,tf):
        y,seg,uv,off,valid,source,alpha,arm=super().forward(x,first,cmd,prev,p0,pose,raw,tf)
        with torch.autocast("cuda",enabled=False):
            hf,mid=bands(y)
            p=seg.sigmoid()
            obs=F.grid_sample(stack(first,p0),uv.detach(),mode='bicubic',padding_mode='border',align_corners=False)
            h2,m2=bands(obs[:,:3])
            features=stack(y,x,obs,arm,raw[:,:4],p,alpha,valid.sigmoid(),y-x,prev-x,hf*8.,mid*6.,h2*7.,m2*5.)
        st=self.tones(features).float()
        uv1=uv+1.8*st[:,:2].tanh().permute(0,2,3,1)/self.centre
        warp=F.grid_sample(stack(first,p0),uv1,mode="bicubic",align_corners=False,padding_mode='border').clamp(0.,1.)
        donor=warp[:,:3];mass=warp[:,3:]*p[:,:1]*valid.sigmoid()
        d1,d2=bands(donor)
        # Learned gains for the two scales. Fixed brightness correction alone cannot restore the phase.
        high=hf*st[:,2:5].tanh()+mass*d1*st[:,5:8].tanh()
        low=mid*st[:,8:11].tanh()+mass*d2*st[:,11:14].tanh()
        shade=st[:,14:17]
        gate=torch.maximum(p[:,1:],.68*raw[:,3:4])
        gain=.16+.84*F.max_pool2d(gate,11,1,5)
        patch=.034*shade+.81*high+.52*low+mass*(.32*st[:,17:18].tanh())*(donor-y)
        result=y+gain*patch
        return result,seg,uv1,off,valid,donor,alpha,arm

