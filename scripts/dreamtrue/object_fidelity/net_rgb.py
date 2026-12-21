"""Full-frame temporal restoration. 24 camera/robot channels, no object identity or pose."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv, stage


class CameraRestorer(nn.Module):
    def __init__(self, w=48):
        super().__init__()
        y, x = torch.meshgrid(torch.linspace(-1,1,240), torch.linspace(-1,1,320), indexing='ij')
        self.register_buffer("coords",torch.stack((x,y))[None],persistent=False)
        self.stem=conv(24,w,5,2)
        self.down1=stage(w,1)
        self.down2=nn.Sequential(conv(w,2*w,3,2),stage(2*w,2))
        self.down3=nn.Sequential(conv(2*w,4*w,3,2),stage(4*w,2))
        self.down4=nn.Sequential(conv(4*w,6*w,3,2),stage(6*w,3))
        self.up3=nn.Sequential(conv(10*w,4*w,1),stage(4*w,1))
        self.up2=nn.Sequential(conv(6*w,2*w,1),stage(2*w,1))
        self.up1=nn.Sequential(conv(3*w,w,1),stage(w,1))
        self.out=nn.Conv2d(w,20,1)
        self.sharp=nn.Sequential(conv(36,32),stage(32,2),nn.Conv2d(32,12,1))
        for layer in (self.sharp[-1],self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, current, first, render, before, after):
        # BGR channels follow the OpenCV training frames. The depth belongs to the robot.
        arm=render[:,3:4]
        present=(arm>0).float()
        diff=current-first
        left=before-current
        right=after-current
        def gap(d):
            return F.avg_pool2d(d.abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)
        wl,wr=torch.exp(-10*gap(left)),torch.exp(-10*gap(right))
        features=torch.cat((current,first,render[:,:3]*present,arm,present,diff,
                            self.coords.expand(len(current),-1,-1,-1),left,right,wl,wr),1)
        # 24 x 240 x 320 -> 48 x 120 x 160 -> 96 x 60 x 80 -> 192 x 30 x 40 -> 288 x 15 x 20.
        a=self.down1(self.stem(features.contiguous(memory_format=torch.channels_last)))
        b=self.down2(a)
        c=self.down3(b)
        d=self.down4(c)
        def up(x,y):
            return torch.cat((F.interpolate(x,scale_factor=2,mode="nearest"),y),1)
        u=self.up1(up(self.up2(up(self.up3(up(d,c)),b)),a))
        # 20 x 120 x 160 -> 5 x 240 x 320. Fifth output is supervised only when training.
        y=F.pixel_shuffle(self.out(u).float(),2)
        static=torch.exp(-7*gap(diff)-3*diff.abs().mean(1,keepdim=True))*y[:,3:4].sigmoid()
        base=current-static*diff+.115*y[:,:3]
        details=torch.cat((current,base-current,(left*wl+right*wr)*.5),1)
        residual=F.pixel_shuffle(self.sharp(F.pixel_unshuffle(details,2).contiguous(memory_format=torch.channels_last)).float(),2)
        return base+.044*residual, y[:,4:5]
