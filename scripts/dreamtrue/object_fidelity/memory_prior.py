"""Causal image prior. The already emitted frames control a learned deconvolution.
The model does not paste RGB from a past view or read a mask, pose or object identifier.
At inference a separate visual detector restricts the output to the estimated surface.
"""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,stage

def pool(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def channels(x):
    return x.contiguous(memory_format=torch.channels_last)
def coefficients(x):
    local=pool(x,3)
    detail=x-local
    middle=local-pool(x,7)
    return torch.cat((x-.5,4.*detail,3.*middle),1)
class TexturePrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.PixelUnshuffle(2),conv(36,40,1),stage(40,1),
                                   conv(40,64,3,2),stage(64,2))
        self.query=nn.Sequential(conv(64,64,1),nn.Conv2d(64,64,1))
        self.bank=nn.Sequential(conv(64,64,1),nn.Conv2d(64,128,1))
        self.inverse=nn.Sequential(conv(192,80,1),stage(80,3),conv(80,4*48,1),nn.PixelShuffle(2))
        self.high=nn.Sequential(nn.PixelUnshuffle(2),conv(36,48,1),stage(48,2))
        self.read=nn.Sequential(conv(96,48),stage(48,2),nn.Conv2d(48,4*12,1),nn.PixelShuffle(2))
        nn.init.zeros_(self.read[-2].weight);nn.init.zeros_(self.read[-2].bias)
    def forward(self,x,refs):
        # Two independent reads. The immutable first frame determines the original finish.
        # Recently emitted crops supply the visible face and an estimate of the current blur.
        b=len(x)
        patch=torch.cat((x[:,None],refs),1)
        coeff=coefficients(patch.flatten(0,1))
        enc=self.encoder(channels(coeff)).unflatten(0,(b,len(refs[0])+1))
        base=enc[:,0]
        q=self.query(channels(base)).flatten(2).transpose(1,2).contiguous()
        k,v=self.bank(channels(enc[:,1:].flatten(0,1))).flatten(2).transpose(1,2).unflatten(0,(b,len(refs[0]))).chunk(2,-1)
        def attend(span):
            keys=k[:,span].flatten(1,2).contiguous()
            vals=v[:,span].flatten(1,2).contiguous()
            ctx=F.scaled_dot_product_attention(q[:,None],keys[:,None],vals[:,None],scale=.11)
            return ctx.squeeze(1).transpose(1,2).reshape_as(base)
        merged=torch.cat((base,attend(slice(0,1)),attend(slice(1,None))),1)
        prior=self.inverse(channels(merged))
        detail=self.high(channels(coeff.unflatten(0,(b,len(refs[0])+1))[:,0]))
        z=self.read(channels(torch.cat([detail,prior],1))).float()
        a,b,c,tint=z.chunk(4,1)
        # Signed local inverse kernels recover edges inferred from the current frame.
        local=pool(x,3)
        local5=pool(x,5)
        sharp=(x-local)*1.65*a.tanh()+(local-local5)*1.2*b.tanh()
        learnt=.061*tint.tanh()+.055*(c-pool(c,3))
        result=x+.32*torch.tanh((sharp+learnt)/.32)
        return result.clamp(0,1)
