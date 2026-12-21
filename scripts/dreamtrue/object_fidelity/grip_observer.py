"""Kinematic image observer for contact-rich videos.

Each update chooses a fixed object, one of the palms or a moving finger,
and an additional slip increment. The input stream is causal. A closed-form
prefix product executes the per-frame correction without teacher forcing.
"""
import torch,math
from torch import nn
from torch.nn import functional as F
def cat(*x):return torch.cat(x,-1)
def prev(t,k=1):
    return torch.cat([t[:,:1].expand(-1,k,*t.shape[2:]),t[:,:-k]],1)[:,:t.shape[1]]
def project(p):
    return p[...,:2]/p[...,2:].clamp_min(.12)*358.64218+p.new_tensor([159.5,119.5])
def upright(r):
    x=F.normalize(r[...,0],dim=-1,eps=1.e-5)
    y=r[...,1]
    y=F.normalize(y-x*(y*x).sum(-1,True),dim=-1,eps=1.e-5)
    z=torch.cross(x,y,dim=-1)
    return torch.stack([x,y,z],-1)
def rotation(u,I):
    a,b,c=u.unbind(-1);z=a*0.
    cross=torch.stack([z,-c,b,c,z,-a,-b,a,z],-1).unflatten(-1,(3,3))
    d=(u*u).sum(-1,True)[...,None]
    return I+(cross+.5*(cross@cross))/(1.+.25*d)
def fingers(tf,I):
    R=tf[...,:3];t=tf[...,3]
    d=R@prev(R).transpose(-1,-2)
    u=t-(d@prev(t)[...,None]).squeeze(-1)
    d=torch.cat([I.expand_as(d[:,:,:1]),d],2)
    u=torch.cat([torch.zeros_like(u[:,:,:1]),u],2)
    return d,u
def scan(A,b):
    """Parallel inclusive scan for X_i=A_i X_{i-1}+b_i. b0 is learned."""
    k=1
    while k<A.shape[1]:
        M=A[:,k:]
        b=torch.cat((b[:,:k],M@b[:,:-k]+b[:,k:]),1)
        A=torch.cat((A[:,:k],M@A[:,:-k]),1)
        k*=2
    return b
def cnn(i,j,k=3,s=1):
    return nn.Sequential(nn.Conv2d(i,j,k,s,k//2,bias=False),nn.GroupNorm(8,j),nn.SiLU())
def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,o))
class MovementObserver(nn.Module):
    def __init__(self,mode='physical'):
        super().__init__()
        self.mode=mode
        self.register_buffer('I',torch.eye(3))
        self.register_buffer('plane',torch.arange(43,dtype=torch.float)*3.)
        self.frame=nn.Sequential(cnn(17+5+3,40,5,2),cnn(40,56,3,2),cnn(56,72,3,2),cnn(72,80,3,2),nn.Flatten(),nn.Linear(80*9,128),nn.LayerNorm(128),nn.SiLU())
        self.anchor=nn.Sequential(cnn(5,40,5,2),cnn(40,56,3,2),cnn(56,72,3,2),cnn(72,80,3,2),nn.Flatten(),nn.Linear(80*16,112),nn.LayerNorm(112),nn.SiLU())
        self.effector=mlp(3*5+9*2+2,72,48)
        self.observation=mlp(128+112+16+2+10+12+6*48,256,192)
        self.filter=nn.GRU(192,192,2,batch_first=True,dropout=.08)
        self.innovation=mlp(192+192,192,7+3+3+3+3+1+2)
        self.base=mlp(112+3,92,3)
        for output in (self.base[-1],self.innovation[-1]):
            nn.init.zeros_(output.bias);output.weight.data.mul_(.04)
        self.innovation[-1].bias.data[0]=.82
    @torch.no_grad()
    def features(self,x,p,tf,pos):
        A,d=fingers(tf,self.I)
        center=p[...,:3];zero=p[...,3:6]
        R=tf[...,:3]
        q=tf[...,3]
        point=q+.066*R[...,0]
        dp=point-center.unsqueeze(2)
        away=point-zero.unsqueeze(2)
        vec=lambda u:(u[...,None,:]@R).squeeze(-2)
        near=(project(center).unsqueeze(2)-project(point))*.021
        state=cat(dp*9.,away*7.,vec(dp)*20.,vec(away)*12.,(point-prev(point))*118.,
                  R.flatten(-2),(A[:,:,1:]-self.I).flatten(-2)*16.,near)
        state=state.clamp(-5.,5.)
        # Spatial moments of the predicted silhouette, present and behind occlusion.
        weights=x[:,:,:, :,3:5]
        size=weights.sum((2,3))
        rel=self.plane
        cx=(weights*rel[None,None,None,:,None]).sum((2,3))/size.clamp_min(1.)
        cy=(weights*rel[None,None,:,None,None]).sum((2,3))/size.clamp_min(1.)
        loc=project(center)-pos
        width=((weights*rel.square()[None,None,None,:,None]).sum((2,3))/size.clamp_min(1.)-cx.square()).clamp_min(0.).sqrt()
        height=((weights*rel.square()[None,None,:,None,None]).sum((2,3))/size.clamp_min(1.)-cy.square()).clamp_min(0.).sqrt()
        moments=cat((cx-loc[...,:1])/10.,(cy-loc[...,1:])/10.,width/25.,height/25.,(size+1.).log()*.2)
        motion=cat((center-prev(center))*78.,(p[...,6:15]-prev(p[...,6:15]))*15.)
        return A,d,state,cat(p,(loc-64.)/64.,moments,motion)
    def forward(self,x,p,tf,origin,ref,is_start=None):
        B,T=x.shape[:2]
        A,d,state,obs=self.features(x,p,tf,origin)
        past=prev(x)
        mixed=cat((x-.5)*2.,(x[...,:5]-past[...,:5])*4.,(x[...,:3]-x[...,5:8])*3.)
        y=self.frame(mixed.flatten(0,1).permute(0,3,1,2)).unflatten(0,(B,T))
        h=self.anchor(F.avg_pool2d(ref.permute(0,3,1,2),2)-.5)
        links=self.effector(state).flatten(2)
        z=self.observation(cat(y,h[:,None].expand(-1,T,-1),obs,links))
        with torch.autocast("cuda",enabled=False):history=self.filter(z.float())[0]
        prediction=self.innovation(cat(history,z)).float()
        origin_delta=self.base(cat(h,p[:,0,3:6])).float()
        with torch.autocast('cuda',enabled=False):
            logit,slip,spin,move,turn,sense,quality=prediction.split([7,3,3,3,3,1,2],-1)
            # The estimated original centre may differ from the true object centre.
            # Changing the material origin also changes where the image-plane rotation acts.
            Q=p[:,:1,3:6]+origin_delta[:,None]*.0035
            R=p[...,6:15].unflatten(-1,(3,3))
            P=p[...,:3]+(R@(Q-p[...,3:6]).unsqueeze(-1)).squeeze(-1)
            Ro=rotation(turn*.085,self.I)@R
            Po=P+move*.0055
            choices=logit.softmax(-1)
            if self.mode=='static':
                choices=F.one_hot(torch.zeros_like(choices[:,:,0],dtype=torch.long),7).float()
            Ar=upright((A*choices[...,None,None]).sum(2))
            U=(d*choices[...,None]).sum(2)
            centre=prev(P)
            rr=rotation(spin*.031,self.I)
            Cv=rr@Ar
            # All residual angular increments are about the object centre, not the camera.
            k=U+((Ar-Cv)@centre[...,None]).squeeze(-1)+slip*.0019
            alpha=torch.sigmoid(1.28+sense)
            if self.mode=='direct':alpha=alpha*0.
            alpha=torch.cat([torch.zeros_like(alpha[:,:1]),alpha[:,1:]],1)
            init=torch.cat([Ro,Po[...,None]],-1)
            # First observation is fixed exactly at the reference, without access to a target.
            first=torch.cat([self.I.expand(B,1,-1,-1),Q.unsqueeze(-1)],-1)
            if is_start is not None:first=torch.where(is_start[:,None,None,None],first,init[:,:1])
            init=torch.cat([first,init[:,1:]],1)
            M=Cv*alpha[...,None]
            bias=init*(1.-alpha[...,None])+torch.cat([k[...,None]*0.+torch.zeros_like(Cv),k[...,None]],-1)*alpha[...,None]
            result=scan(M,bias)
            Rt=upright(result[...,:3]);Pt=result[...,3]
            return (Pt,Rt,Q,quality),(Cv,k,logit,alpha,Po,Ro,A,d)

