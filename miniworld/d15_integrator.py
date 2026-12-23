"""D1.5: differentiable rigid body solver. SI units, world-frame COM and velocities.
Four successive 48ms samples per latent. Contacts are approximate: a table plane
and moving finger capsules against 128 supports of the asset collision surface.
No recorded trajectory or simulation rollout is consulted here.
"""
import torch

DT = 0.048
SUBSTEPS = 4

def cross(a,b):
    return torch.linalg.cross(a,b,dim=-1)

def mv(m,v):
    return (m@v.unsqueeze(-1)).squeeze(-1)

def exp_so3(r,eye):
    x,y,z=r.unbind(-1)
    o=x*0
    K=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).reshape(-1,3,3)
    a=(r.square().sum(-1)+1e-12).sqrt()[:,None,None]
    return eye + (a.sin()/a)*K + .5*((.5*a).sin()/(.5*a)).square()*(K@K)

def limited(x,cap):
    return x*(cap/(x.square().sum(-1,True)+1e-12).sqrt()).clamp_max(1.)

def step4(initial,act,pads,body):
    """initial Bx18 = COM,R(9),v,w. act Bx4x6 bounded force/torque coefficients.
    pads Bx5x4x3x3 = 4 finger tips, each represented by three sphere centres.
    body = local supports [128,3], mass, local inertia and inverse, constants.
    """
    p,R,v,w=initial.split([3,9,3,3],-1)
    R=R.reshape(-1,3,3)
    pts,mass,I,Iinv,eye,up=body
    h=DT/SUBSTEPS
    results=[]
    for i in range(4):
        delta=(pads[:,i+1]-pads[:,i])/DT
        a,alpha=act[:,i].chunk(2,-1)
        for sub in range(SUBSTEPS):
            radius=pts@R.transpose(-2,-1)
            at=p[:,None]+radius
            centers=pads[:,i]+delta*(h*(sub+.5))
            # Nearest surface sample per finger, smooth contact switch.
            near=at[:,None,None]-centers[:,:,:,None]
            dist=near.square().sum(-1).flatten(2)
            ds,j=dist.min(-1)
            d=(ds+1e-10).sqrt()[...,None]
            def take(t,j):
                return t.gather(2,j[...,None,None].expand(-1,-1,1,3)).squeeze(2)
            rf=radius.gather(1,(j%128)[...,None].expand(-1,-1,3))
            nf=take(near.flatten(2,3),j)/d
            df=take(delta,j//128)
            gap=d-.009
            fg=((.002-gap)/.003).clamp(0,1)
            # Gravity and the friction/contact wrench predicted by the Transformer.
            # Coefficients give specific force and specific moment, converted to SI.
            gate=fg.amax(1)
            force=mass*(18.*a*gate-9.81*up)
            Iw=R@I@R.transpose(-2,-1)
            inv=R@Iinv@R.transpose(-2,-1)
            moment=mv(Iw,70.*alpha*gate)
            v=v+h*force/mass
            w=w+h*mv(inv,moment-cross(w,mv(Iw,w)))
            # Contact impulses at fingertips with Coulomb tangential bound.
            vr=v[:,None]+cross(w[:,None],rf)-df
            vn=(vr*nf).sum(-1,True)
            eff=1/mass[:,None]+(cross(rf,nf)*(cross(rf,nf)@inv)).sum(-1,True)
            jn=((-.32*gap.clamp_max(0)/h-vn).clamp(0,2)*fg/eff.clamp_min(1))
            jt=limited(-(vr-vn*nf)*mass[:,None],.65*jn)
            impulse=.52*(jn*nf+jt)
            v=v+impulse.sum(1)/mass
            w=w+mv(inv,cross(rf,impulse).sum(1))
            # Plane reaction and friction at the centre of the support patch.
            inside=((at[...,0].abs()<=.6)&(at[...,1].abs()<=.35))
            z=at[...,2]-.74*inside.float()
            low=z.amin(1,True)
            patch=(1-(z-low)/.0018).clamp_min(0)
            lever=(radius*patch[...,None]).sum(1)/patch.sum(1,True)
            # A flat, centred support is stable regardless of sample asymmetry.
            reach=(radius[...,:2].abs()*patch[...,None]).amax(1)
            xy=lever[:,:2]
            xy=torch.where(xy.abs()<reach*.3,0.,xy)
            lever=torch.cat([xy,lever[:,2:]],-1)
            at_rest=v+cross(w,lever)
            normal=at_rest[:,2:]
            support=((.001-low)/.001).clamp(0,1)
            axis=cross(lever,up)
            denom=1/mass+(axis*mv(inv,axis)).sum(-1,True)
            reaction=(.18*(-low).clamp_min(0)/h-normal).clamp_min(0)*support/denom
            friction=limited(-(at_rest-normal*up)*mass,.5*reaction)
            imp=reaction*up+friction
            v=limited(v+imp/mass,4.)
            w=limited((w+mv(inv,cross(lever,imp)))*(1-.035*support),28.)
            R=exp_so3(w*h,eye)@R
            p=p+h*v
            # Resolve residual normal penetration, no tangential pose correction.
            znew=(pts*R[:,None,2]).sum(-1)+p[:,2:]-.74*inside.float()
            p=p+(-znew.amin(1,True)).clamp_min(0)*up
        results.append(torch.cat((p,R.flatten(1),v,w),-1))
    return torch.stack(results,1)

class _Replay(torch.autograd.Function):
    """Recompute each segment before VJP so no forward buffers alias other steps."""
    @staticmethod
    def forward(ctx,cache,state,wrench,pads,*body):
        ctx.cache=cache
        ctx.save_for_backward(state,wrench,pads,*body)
        return cache.run((state,wrench,pads,*body))
    @staticmethod
    def backward(ctx,grad):
        c=ctx.cache
        c.run(ctx.saved_tensors,grad)
        return (None,None,c.dw.clone(),None,*([None]*6))

class Segment:
    """One CUDA graph per process and mode. Clip backprop horizon at one latent
    (four video frames), carry predicted state continuously across boundaries."""
    def __init__(self):
        self.graph=None
    def __call__(self,state,wrench,pads,body):
        args=(state.detach(),wrench,pads,*body)
        if not state.is_cuda:
            return step4(args[0],wrench,pads,body)
        training=torch.is_grad_enabled() and wrench.requires_grad
        if self.graph is None or training!=self.training:
            self.capture(args,training)
        assert state.shape==self.buf[0].shape
        return _Replay.apply(self,*args) if training else self.run(args)
    def capture(self,args,training):
        self.training=training
        self.buf=[t.detach().contiguous().clone() for t in args]
        s,w,p,*b=self.buf
        w.requires_grad_(training)
        stream=torch.cuda.Stream(device=s.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                y=step4(s,w,p,b)
                if training:
                    self.grad=torch.zeros_like(y)
                    torch.autograd.grad(y,w,self.grad)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.y=step4(s,w,p,b)
            if training:
                self.vjp=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.vjp,stream=stream):
                    self.dw,=torch.autograd.grad(self.y,w,self.grad)
        torch.cuda.current_stream().wait_stream(stream)
    @torch.no_grad()
    def run(self,args,grad=None):
        for a,b in zip(self.buf,args,strict=True):
            a.copy_(b)
        self.graph.replay()
        if grad is None:return self.y.clone()
        self.grad.copy_(grad)
        self.vjp.replay()
