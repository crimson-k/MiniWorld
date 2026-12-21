"""Causal, compression-aware temporal memory. The query reads four consecutive
decoded forecast frames, ending exactly on the current frame, plus appearance
descriptors computed from the first and previously emitted object crops.
"""
from net import conv,stage
from surface_lookup import fmt,pool
import torch
from torch import nn
from torch.nn import functional as F

class PacketReader(nn.Module):
    def __init__(self):
        super().__init__()
        # Packet memory keeps the different temporal phases of a Wan latent.
        self.phase=nn.Sequential(nn.PixelUnshuffle(2),conv(96,64,1),stage(64,2))
        self.body=nn.Sequential(conv(64,96,3,2),stage(96,2))
        self.memory=nn.Sequential(nn.PixelUnshuffle(2),conv(24,32,1),stage(32,1),
                                   conv(32,64,3,2),stage(64,2),nn.Conv2d(64,80,1))
        self.key=nn.Conv2d(96,32,1)
        self.strength=nn.Parameter(torch.tensor(2.86))
        self.recover=nn.Sequential(conv(192,112,1),stage(112,3),conv(112,224,1),nn.PixelShuffle(2))
        self.detail=nn.Sequential(conv(120,80,1),stage(80,3),nn.Conv2d(80,32,1),nn.PixelShuffle(2))
        self.detail[-2].weight.data.mul_(.12)
        nn.init.zeros_(self.detail[-2].bias)

    def forward(self,source,slots,mode='memory'):
        b,n=slots.shape[:2]
        assert n==3 and source.shape[1]==4
        # Expose the current image, signed changes vs. the previous phases and
        # their high-frequency components. No future frame is encoded.
        images=source.flatten(1,2)
        if mode=='single':images=source[:,-1:].expand_as(source).flatten(1,2)
        xyz=images.view(b,4,3,128,128)
        change=torch.cat(((xyz[:,:3]-xyz[:,3:])*2.,xyz[:,3:]-.5),1)
        phase=self.phase(fmt(torch.cat((change.flatten(1,2),(images-pool(images,5))*4.),1)))
        h=self.body(phase)
        q=F.normalize(self.key(h).flatten(2).transpose(1,2).float(),dim=2)*self.strength.clamp(2.00,3.60).exp()
        prior=slots.flatten(0,1)
        features=self.memory(fmt(torch.cat((prior-.5,(prior-pool(prior,5))*4.),1)))
        k,v=features.flatten(2).transpose(1,2).unflatten(0,(b,n)).split((32,48),-1)
        k=F.normalize(k.float(),dim=3)
        def read(s):
            a=F.scaled_dot_product_attention(q[:,None].to(v),k[:,s].flatten(1,2)[:,None].to(v),
                         v[:,s].flatten(1,2)[:,None],scale=1.)
            return a[:,0].transpose(1,2).reshape(b,48,32,32)
        first=read(slice(0,1))
        active=read(slice(1,None))
        after=self.recover(fmt(torch.cat((h,first,active),1)))
        residual,edges,vis,reliable=self.detail(fmt(torch.cat((after,phase),1))).float().split((3,3,1,1),1)
        correction=.05*residual+.12*(edges-pool(edges,5))
        return source[:,-1]+correction,.12*(edges-pool(edges,5)),vis,reliable
