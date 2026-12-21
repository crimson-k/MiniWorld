"""Estimate rigid motion through touch, rolling/sliding and the measured image residual.
During inference all observations are synthesized by the action-conditioned video model.
Contact labels are not required in this module.
"""
from grip_observer import *
from proximity_field import FingerField
def centered(v,q):
    t=v[...,:3];base=v[...,3:6];r=v[...,6:15].unflatten(-1,(3,3))
    return t+(r@(q-base)[...,None]).squeeze(-1),r
def relative(p,q,r):return cat(p,q.expand_as(p),r.flatten(-2))
def packed(a,b):
    return cat((a[...,:3]-b[...,:3])*135.,(a[...,6:15]-b[...,6:15])*15.).clamp(-6.,6.)
class ContactKalman(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.register_buffer('I',torch.eye(3))
        self.contact=mlp(28*2+6,72,40)
        self.represent=mlp(3*12+5*12+2+6*3+4*40,192,152)
        self.filter=nn.GRU(152,152,2,batch_first=True,dropout=.09)
        self.switch=mlp(304,96,6)
        self.innovation=mlp(304+6,176,7+6+3+3+6+2+1+2)
        layer=self.innovation[-1]
        layer.weight.data.mul_(.02);layer.bias.data.zero_()
        layer.bias.data[0]=1.2
        layer.bias.data[13:16]=layer.bias.new_tensor([1.9,.2,-.9])
        layer.bias.data[16:19]=layer.bias.new_tensor([.9,.5,-.7])
    def forward(self,args):
        image,prior,local,pads,field,is_start=args
        B,T=prior.shape[:2]
        Q=prior[:,:1,3:6]
        p,r=centered(prior,Q)
        b,s=centered(local,Q)
        g,z=centered(image,Q)
        w=relative(p,Q,r);h=relative(b,Q,s);f=relative(g,Q,z)
        A,d=fingers(pads,self.I)
        mode=self.mode
        hand=pads[:,:,[1,2,4,5]]
        xyz=hand[...,3]+.062*hand[...,0]
        world=cat((xyz-p[:,:,None])*10.,(xyz-prev(xyz))*115.).clamp(-6,6)
        near=field if mode!='mute' else torch.zeros_like(field)
        task=cat(near,near-prev(near),world)
        tactile=self.contact(task).flatten(2)
        u=pads[...,3]+pads[...,0]*.062
        misc=cat(w[...,:3],w[...,6:],h[...,:3],h[...,6:],f[...,:3],f[...,6:],
            packed(h,w),packed(f,w),packed(w,prev(w)),packed(h,prev(h)),packed(f,prev(f)),
            prior[...,15:16],image[...,15:16],(u-p[:,:,None]).flatten(2)*6.,tactile)
        emb=self.represent(misc)
        with torch.autocast('cuda',enabled=False):mem=self.filter(emb.float())[0]
        y=cat(mem,emb)
        pressure=self.switch(y).float().unflatten(-1,(2,3))
        hint=pressure.sigmoid().flatten(2) if mode!='mute'else pressure.flatten(2)*0.
        refine=self.innovation(cat(y,hint)).float()
        with torch.autocast('cuda',enabled=False):
            logits,motion,wt,wr,residual,hold,first,quality=refine.split([7,6,3,3,6,2,1,2],-1)
            # Difference between a contacting finger and a stable grasp remains learnable.
            dp=wt.softmax(-1);dr=wr.softmax(-1)
            x0=dp[:,:,0:1]*p+dp[:,:,1:2]*b+dp[:,:,2:3]*g+residual[...,:3]*.003
            r0=dr[:,:,0:1,None]*r+dr[:,:,1:2,None]*s+dr[:,:,2:3,None]*z
            r0=rotation(residual[...,3:]*.053,self.I)@upright(r0)
            if mode=='law':
                active=F.logsigmoid(pressure[:,:,:,0]).clamp(-5.,0.)
                bias=cat(active[:,:,0:1].expand(-1,-1,3),active[:,:,1:2].expand(-1,-1,3))
                logits=logits+F.pad(.58*bias,(1,0))
            probs=logits.softmax(-1)
            coupling=upright((A*probs[...,None,None]).sum(2))
            step=rotation(motion[...,3:]*.023,self.I)@coupling
            shift=(d*probs[...,None]).sum(2)+((coupling-step)@prev(p)[...,None]).squeeze(-1)+motion[...,:3]*.0011
            # Reference may resume when the object was never actually touched.
            initialized=torch.where(is_start[:,None,None],Q,x0[:,:1])
            initialR=torch.where(is_start[:,None,None,None],self.I,r0[:,:1])
            stable=torch.sigmoid(first-3.)
            r0=upright((1.-stable[...,None])*r0+stable[...,None]*self.I)
            x0=torch.lerp(x0,Q,stable)
            x0=torch.cat([initialized,x0[:,1:]],1)
            r0=torch.cat([initialR,r0[:,1:]],1)
            retention=torch.sigmoid(hold+1.45)
            retention=torch.cat([retention[:,:1]*0.,retention[:,1:]],1)
            ap,ar=retention.split(1,2)
            x=scan(step*ap[...,None],((1.-ap)*x0+ap*shift)[...,None]).squeeze(-1)
            R=upright(scan(step*ar[...,None],r0*(1.-ar[...,None])))
            return (x,R,Q,quality),(step,shift,logits,retention,x0,r0,A,d),pressure

