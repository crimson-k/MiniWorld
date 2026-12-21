"""Causal recurrent scene decomposition. The hidden state contains prior predictions only."""
from frame_memory_inputs import SIDE
import torch
from torch import nn
from torch.nn import functional as F
from causal_surface import stack,pointgrid

def conv(i,o,k=3,s=1):
    return nn.Sequential(nn.Conv2d(i,o,k,s,padding=k//2,bias=False),nn.GroupNorm(8,o),nn.SiLU())
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.res=nn.Sequential(conv(d,d),nn.Conv2d(d,d,3,padding=1))
    def forward(self,x):return x+.45*self.res(x)
def head(n,k):
    return nn.Sequential(conv(n,64,1),Residual(64),nn.Conv2d(64,k,3,padding=1))
def peak(x):return x-F.avg_pool2d(x,5,1,2,count_include_pad=False)
def read(q,p):
    return F.grid_sample(q.float(),p.permute(0,2,3,1),align_corners=False,padding_mode='zeros')
class VideoMemory(nn.Module):
    def __init__(self,registered=True):
        super().__init__()
        self.registered=registered
        self.down=nn.Sequential(nn.PixelUnshuffle(2),conv(4*28,64,1),Residual(64),Residual(64))
        self.context=nn.Sequential(conv(64,88,3,2),Residual(88),Residual(88),conv(88,96,3,2),Residual(96),
            nn.Conv2d(96,256,3,padding=1),nn.PixelShuffle(2),Residual(64),
            nn.Conv2d(64,160,3,padding=1),nn.PixelShuffle(2))
        self.compress=conv(104,64,1)
        self.align=head(64+48+3*4+4,3+6)
        self.propose=head(64+48+3*4,96)
        self.emit=nn.Sequential(conv(64+48+3*4*4,72,1),Residual(72),Residual(72),nn.Conv2d(72,4*10,3,padding=1),nn.PixelShuffle(2))
        for out in [self.align[-1],self.emit[-2]]:
            out.weight.data.mul_(.02);out.bias.data.zero_()
        self.register_buffer('base',pointgrid(SIDE,SIDE),persistent=False)
    def encode(self,x,flow):
        y=x[:,:3]
        f=stack(x,flow.clamp(-18.,18.)/12.,5.*peak(y),2.*(y-x[:,3:6]))
        a=self.down(f)
        return self.compress(stack(a,self.context(a)))
    def step(self,x,flow,offset,code,state=None):
        y=x[:,:3]
        center=SIDE/2.
        prior=x[:,6:7].clamp(.01,.99)
        hand=x[:,16:17].clamp(.01,.99)*(1.-prior)
        base=self.base.expand(len(x),-1,-1,-1)+offset[:,:,None,None]/center
        wrist,object0=flow.chunk(2,1)
        if not self.registered:object0=object0*0.;wrist=wrist*0.
        g0=torch.stack([base,base+object0/center,base+wrist/center],1)
        w0=torch.cat([(1.-prior-hand).clamp_min(.012),prior,hand],1)
        init=(g0*w0[:,:,None]).sum(1)
        if state is not None:
            previous,old=state
            rough=read(old,init)
            approx=read(previous,F.avg_pool2d(init,2))
        else:
            rough=y
            approx=y.new_zeros((len(x),48,SIDE//2,SIDE//2))
        q=self.align(stack(code,approx,F.pixel_unshuffle(rough,2),F.avg_pool2d(flow,2)/12.)).float()
        delta=F.interpolate(q,scale_factor=2,mode='bilinear',align_corners=False)
        w=(delta[:,:3]+w0.log()).softmax(1)
        grid=g0+2.5*delta[:,3:].view(len(x),3,2,SIDE,SIDE).tanh()/center
        if state is not None:
            # Treat robot, moving object, and fixed camera as separate surfaces at occlusion boundaries.
            prev_fit=[];prev_h=[]
            for j in range(3):
                a=grid[:,j]
                prev_fit.append(read(old,a)*w[:,j:j+1])
                prev_h.append(read(previous,F.avg_pool2d(a,2))*F.avg_pool2d(w[:,j:j+1],2))
            seen=sum(prev_fit);active=sum(prev_h)
        else:seen,active=rough,approx
        sample=F.pixel_unshuffle(seen,2)
        keep,proposal=self.propose(stack(code,active,sample)).float().chunk(2,1)
        keep=.90*(keep-.25).sigmoid()
        nxt=keep*active+(1.-keep)*proposal.tanh()
        content=stack(seen,seen-y,x[:,8:11],x[:,3:6])
        z=self.emit(stack(code,nxt,F.pixel_unshuffle(content,2))).float()
        # The previous image contributes high-frequency content only when the learned confidence allows it.
        prefer=(z[:,3:4]-1.8).sigmoid()
        visible=x[:,11:12]*(z[:,4:5]-2.2).sigmoid()*prior
        hp=peak(y)
        signal=prefer*(peak(seen)-hp)+visible*(peak(x[:,8:11])-hp)
        level=(z[:,5:6]-2.6).sigmoid()
        out=y+.05*z[:,:3]+signal+level*(seen-y)
        return out,(nxt,out),z[:,6:8],w,z[:,8:]
    def forward(self,x,flow,offset,history=None):
        n,b=x.shape[:2]
        code=self.encode(x.flatten(0,1),flow.flatten(0,1)).unflatten(0,(n,b))
        results=[]
        for i in range(n):
            y,history,v,w,q=self.step(x[i],flow[i],offset[i],code[i],history)
            results.append((y,v,w,q))
        return tuple(torch.stack(a)for a in zip(*results)),history

