"""Training only: local material realism using multilevel DINO-small patch features.
The frozen teacher is not the encoder used in evaluation. Neither teacher nor discriminator
is loaded at deployment. Annotations enter only the scalar training objective and sampling.
"""
import torch,math
from torch.nn import functional as F
from torch import nn
from patch_feature_teacher import make_teacher,zoom
def spect(a,b,k=3):
    return nn.utils.parametrizations.spectral_norm(nn.Conv2d(a,b,k,1,k//2))
class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.ModuleList([nn.Conv2d(384,64,1)for _ in range(4)])
        self.discriminator=nn.Sequential(spect(256,96,1),nn.LeakyReLU(.2),spect(96,96),
            nn.LeakyReLU(.2),spect(96,1))
        self.temporal=nn.Sequential(spect(128,64),nn.LeakyReLU(.2),spect(64,1))
    def forward(self,h):
        v=[a(x.transpose(1,2).unflatten(-1,(14,14))*19.)for a,x in zip(self.inp,h)]
        p=F.leaky_relu(torch.cat(v,1),.2)
        x,y=p.chunk(2)
        j=self.discriminator(p).float().flatten(1)
        k=self.temporal((y-x)[:,:128]).float().flatten(1)
        return j,k
def features(model,z):
    z=(z[:,[2,1,0]].clamp(0,1)-z.new_tensor([.485,.456,.406])[None,:,None,None])/.225
    z=model.prepare_tokens_with_masks(z)
    layers=[]
    for i,mod in enumerate(model.blocks):
        z=mod(z)
        if i in (2,5,8,10):
            layers.append(F.normalize(model.norm(z[:,1:]).float(),dim=-1))
        if i==10:break
    return layers
class PatchJudge:
    def __init__(self,mode):
        self.encoder=make_teacher()
        self.mode=mode
        self.critic=Critic().cuda().to(memory_format=torch.channels_last)
        self.opt=torch.optim.Adam(self.critic.parameters(),lr=1.4e-4,betas=(0.,.94),fused=True)
        self.step=0
    def __call__(self,y,gt,focus):
        self.step+=1
        a,b,s=zoom(y,gt,focus,True)
        # Moderate simultaneous illumination and scale augmentation. Shared across a frame pair.
        jitter=(torch.rand(len(y)//2,3,1,1,device=y.device)-.5).repeat(2,1,1,1)
        a=a+.08*jitter;b=b+.08*jitter
        with torch.no_grad():fb=features(self.encoder,b)
        fa=features(self.encoder,a)
        w=.22+F.avg_pool2d(s.detach(),14,14).flatten(1)
        wp=torch.minimum(*w.chunk(2))
        mean=lambda x,z:(x*z).sum()/z.sum()
        reg=temp=texture=0.
        for u,v in zip(fa,fb):
            diff=u-v
            reg+=.25*mean(diff.square().sum(2),w)
            p,q=diff.chunk(2)
            temp+=.25*mean((p-q).square().sum(2),wp)
            # Gram matrices of patch relationships penalize loss of within-object pattern contrast.
            with torch.autocast('cuda',enabled=False):
                gram=lambda x:x@x.transpose(1,2)
                texture+=.25*mean((gram(u)-gram(v)).abs(),w[:,:,None]*w[:,None,:])
        if self.mode=='critic':
            c=self.critic
            c.train().requires_grad_(True)
            self.opt.zero_grad(set_to_none=True)
            r,t=c([torch.cat([x.detach(),v],0)for x,v in zip(fa,fb)])
            def disc(p,mask):
                fake,real=p.chunk(2)
                return mean(F.relu(1+fake)+F.relu(1-real),mask)
            d=disc(r,w)+.35*disc(t,wp)
            d.backward()
            torch.nn.utils.clip_grad_norm_(c.parameters(),4.,error_if_nonfinite=True)
            self.opt.step()
            c.eval().requires_grad_(False)
            p,q=c(fa)
            adversarial= -mean(p,w)-.35*mean(q,wp)
        else:
            d=adversarial=reg.new_zeros(())
        self.log=(texture,d.detach(),adversarial)
        return reg,temp,2.6*texture+.093*min(self.step/160,1.)*adversarial

