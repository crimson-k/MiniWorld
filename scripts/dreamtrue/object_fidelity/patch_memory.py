"""Causal image-space patch memory. Kept separate from the denoiser and the RGB control."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage
from net_rgb import CameraRestorer

class PatchRetriever(nn.Module):
    # 8x8 non-overlapping patches. Learn an RGB descriptor, retain the actual RGB details as values.
    def __init__(self):
        super().__init__()
        self.desc=nn.Sequential(conv(48,48,3),stage(48,1),conv(48,64,3,2),stage(64,2))
        self.key=nn.Conv2d(64,48,1)
        self.query=nn.Conv2d(64,48,1)
        self.use=nn.Conv2d(64,1,1)
        self.add=nn.Sequential(conv(192+64,96,1),stage(96,1),nn.Conv2d(96,64,1))
        self.blend=nn.Sequential(conv(64*3,96,1),stage(96,1),nn.Conv2d(96,64,1))
        self.gain=nn.Parameter(torch.tensor(2.9))
    def forward(self,x,refs,ablate=None):
        # x is already generated. Refs [B,R,3,H,W] are the initial observation and completed past outputs.
        b=len(x)
        r=refs.shape[1]
        full=torch.cat([x[:,None],refs],1).flatten(0,1)
        d=self.desc(F.pixel_unshuffle(full,4).contiguous(memory_format=torch.channels_last))
        vis=self.use(d).float().view(b,r+1,1,30,40)
        q0=d.view(b,r+1,64,30,40)[:,0]
        mem=d.view(b,r+1,64,30,40)[:,1:].flatten(0,1)
        q=F.normalize(self.query(q0).float(),dim=1).flatten(2).transpose(-2,-1)
        k=F.normalize(self.key(mem).float(),dim=1).flatten(2).transpose(-2,-1)
        prior=F.logsigmoid(vis[:,1:]).reshape(b*r,1200,1)
        # Attention uses the soft reliability logit as a key bias. No ID/texture lookup.
        q=F.pad(q*self.gain.float().clamp(2.0,3.7).exp(),(0,16))
        q[:,:,48]=1.
        k=F.pad(torch.cat([k,.75*prior],-1),(0,15)).view(b,r*1200,64)
        high=refs.flatten(0,1)
        high=high-F.avg_pool2d(high,5,1,2,count_include_pad=False)
        raw=F.pixel_unshuffle(high,8)
        values=self.add(torch.cat([raw*8,mem],1))
        values=values.reshape(b,r,64,1200).permute(0,1,3,2)
        # First image and temporal candidates are retrieved separately.
        def attend(kk,vv):
            y=F.scaled_dot_product_attention(q[:,None].to(vv),kk[:,None].to(vv),vv[:,None],scale=1.)
            return y.squeeze(1).transpose(-1,-2).reshape(b,64,30,40)
        a=attend(k[:,:1200],values[:,0].contiguous())
        u=attend(k[:,1200:],values[:,1:].flatten(1,2).contiguous())
        if ablate=='anchor':u=a
        if ablate=='off':u=a=torch.zeros_like(a)
        if self.training:
            change=torch.rand(b,1,1,1,device=u.device)
            u=torch.where(change<.17,a,u)
            a=torch.where(change<.055,torch.zeros_like(a),a)
            u=torch.where(change<.055,torch.zeros_like(u),u)
        return self.blend(torch.cat((a,u,q0),1)),vis

class CausalTexture(CameraRestorer):
    def __init__(self):
        super().__init__()
        self.memory=PatchRetriever()
        self.adjust=nn.Sequential(conv(256,192,1),stage(192,1),nn.Conv2d(192,192,1))
        self.tone=nn.Sequential(conv(64,96,1),stage(96,2),nn.Conv2d(96,3*64,1))
        for mod in (self.adjust[-1],self.tone[-1]):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self,current,first,render,history,ablate=None):
        arm=render[:,3:4]
        present=(arm>0).float()
        diff=current-first
        left=history[:,0]-current
        right=history[:,1]-current
        def gap(d):
            return F.avg_pool2d(d.abs().mean(1,keepdim=True),5,1,2,count_include_pad=False)
        wl,wr=torch.exp(-10*gap(left)),torch.exp(-10*gap(right))
        features=torch.cat((current,first,render[:,:3]*present,arm,present,diff,
                           self.coords.expand(len(current),-1,-1,-1),left,right,wl,wr),1)
        a=self.down1(self.stem(features.contiguous(memory_format=torch.channels_last)))
        b=self.down2(a)
        c=self.down3(b)
        # Only RGB already available at this time, including the fixed first image.
        patch,vis=self.memory(current,torch.cat((first[:,None],history),1),ablate)
        c=c+self.adjust(torch.cat((c,patch),1))
        d=self.down4(c)
        def up(x,y):
            return torch.cat((F.interpolate(x,scale_factor=2,mode='nearest'),y),1)
        u=self.up1(up(self.up2(up(self.up3(up(d,c)),b)),a))
        y=F.pixel_shuffle(self.out(u).float(),2)
        static=torch.exp(-7*gap(diff)-3*diff.abs().mean(1,keepdim=True))*y[:,3:4].sigmoid()
        base=current-static*diff+.115*y[:,:3]
        details=torch.cat((current,base-current,(left*wl+right*wr)*.5),1)
        residual=F.pixel_shuffle(self.sharp(F.pixel_unshuffle(details,2).contiguous(memory_format=torch.channels_last)).float(),2)
        patch_res=F.pixel_shuffle(self.tone(patch).float(),8)
        roi=torch.sigmoid(y[:,4:5])
        image=base+.044*residual+.052*patch_res*(.08+.92*roi)
        return image,y[:,4:5],vis
