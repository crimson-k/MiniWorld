"""D1.5 physics stream between visual blocks 16 and 17 (1-based)."""
import torch
from torch import nn
from torch.nn import functional as F
from .d15_batch import NativeBatch
from .d15_integrator import exp_so3

def project(world):
    x,y,z=world.unbind(-1)
    depth=.6*y-.8*z+1.35
    uv=torch.stack((x+.032,-.8*y-.6*z+.45),-1)
    return uv/depth[...,None].clamp_min(.08)*(358.64218/16),depth

def normalized(s):
    return torch.cat([s[...,:2]*3,(s[...,2:3]-.74)*3,s[...,3:12],s[...,12:15],s[...,15:]/8],-1)

def negative_factors(outside, source, strength):
    """Exact -strength * outside[q] * source[k] for earlier keys only.

    Q has one channel per query group; the key is active in all later
    channels. Old cached keys predate every query. Round up for FlashAttention.
    """
    t=outside.size(1)
    n=source.size(1)
    assert n>=t
    channels=(t+7)//8*8
    i=torch.arange(channels,device=outside.device)
    q=(torch.arange(t,device=i.device)[:,None]==i)
    k=(torch.arange(t-n,t,device=i.device)[:,None]<i)
    return (-strength*outside[...,None]*q[:,None,:]).flatten(1,2), (source[...,None]*k[:,None,:]).flatten(1,2)

class DualPhysics(nn.Module):
    """Only the state of a finished clean chunk can advance the streaming clock."""
    def __init__(self,dim,bias,negative_bias=0.):
        super().__init__()
        self.bias=bias
        self.negative_bias=negative_bias
        self.engine=NativeBatch()
        self.visual=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256))
        # Each of the four RGB transitions is queried by its current gripper
        # geometry, commanded motion and freshly integrated PhysX state.
        self.query=nn.Sequential(nn.Linear(18+24,128),nn.SiLU(),nn.Linear(128,128))
        self.ff=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,128))
        # xyz, SO(3) tangent, linear and angular velocity in world axes.
        self.correction=nn.Linear(128,12)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.to_q=nn.Linear(dim,64)
        self.to_kv=nn.Sequential(nn.Linear(18,128),nn.SiLU(),nn.Linear(128,128))
        self.write=nn.Linear(64,dim,bias=False)
        nn.init.zeros_(self.write.weight)
        y,x=torch.meshgrid(torch.arange(15),torch.arange(20),indexing='ij')
        self.register_buffer('grid',torch.stack((x-9.5,y-7.),-1).reshape(300,2),persistent=False)

    def prepare(self,pads,asset,state,valid,arm,initial):
        self.pads=pads
        self.state0=initial
        self.labels=state if self.training else None
        self.valid=valid
        self.next_latent=0
        self.old=None
        self.old_source=None
        self.trace=[]
        self.points=asset[:,13:].reshape(-1,128,3)
        self.arm=F.avg_pool2d(arm[:,0,::4].float(),16,16).flatten(2).clamp(0,1)

    def correct(self,raw,h):
        # raw [B,4,18] -> corrected [B,4,18]. Distances in m, velocities
        # in m/s and rad/s. Left-compose a world-frame SO(3) increment.
        if not self.training and getattr(self,"disable_correction",False):return raw
        delta=self.correction(h+self.ff(h)).float().tanh()
        with torch.autocast('cuda',enabled=False):
            p,R,v,w=raw.split([3,9,3,3],-1)
            dp,dr,dv,dw=delta.chunk(4,-1)
            rot=exp_so3(.1*dr.reshape(-1,3),torch.eye(3,device=raw.device)[None])
            R=(rot@R.reshape(-1,3,3)).reshape_as(R)
            return torch.cat((p+.01*dp,R,v+.1*dv,w+dw),dim=-1)

    def advance(self,x,start,commit):
        b,n,d=x.shape
        t=n//300
        assert self.next_latent==start and t>0 and n==300*t
        # Each latent sees only its own block-causal visual token map.
        feats=self.visual(x).view(b,t,300,2,4,32)
        k,v=feats.permute(3,0,1,4,2,5).unbind(0)
        s=self.state0
        frames=[]
        if not start:frames.append(s[:,None])
        first=int(start==0)
        mode='commit' if self.training or commit else 'preview'
        for j in range(first,t):
            off=4*(start+j-1)
            raw=self.engine.step(mode if j==first else 'more',off,s)
            pads=self.pads[:,off:off+5]
            centers=pads.mean(3)
            rel=(centers[:,1:]-raw[:,:,None,:3]).flatten(2)
            diff=(centers[:,1:]-centers[:,:-1]).flatten(2)
            f=torch.cat([normalized(raw),rel*4,diff*20],-1)
            q=self.query(f)
            uv,_=project(raw[:,:,:3])
            proximity=-.125*(self.grid[None,None]-uv[:,:,None]).square().sum(-1).clamp_max(60)
            y=F.scaled_dot_product_attention(q.view(b,4,4,32).transpose(1,2),k[:,j],v[:,j],
                                            attn_mask=proximity[:,None,:,:])
            h=q+y.transpose(1,2).reshape(b,4,128)
            group=self.correct(raw,h)
            frames.append(group)
            s=group[:,-1].detach()
        if commit and t>first:
            self.engine.finish(s)
        raw=torch.cat(frames,1)
        if commit:self.trace.append(raw.detach())
        if commit:
            self.state0=s.clone()
            self.next_latent=start+t
        if self.training:
            # GT after frame zero enters the loss only. Exclude padding and the seed.
            assert start==0 and not commit and raw.shape==self.labels.shape
            error=(raw[:,1:]-self.labels[:,1:]).abs()
            parts=torch.stack([u.mean(-1)/scale for u,scale in zip(error.split([3,9,3,3],-1),
                                                               (.05,.3,.3,4.))],-1)
            valid=self.valid[:,1:,None].float()
            self.parts=(parts*valid).sum((0,1))/valid.sum().clamp_min(1.)
            self.state_loss=self.parts.mean()
        return raw[:,::4] if not start else raw[:,3::4]

    def correspondence(self,states,start):
        # First 8 farthest-point anchors on the same rigid mesh. A token has
        # eight nonnegative affinities. Their dot product adds a bounded
        # correspondence bonus to the attention logits without a T^2 mask.
        b,t,_=states.shape
        R=states[:,:,3:12].reshape(b,t,3,3)
        obj=self.points[:,None,:8]@R.transpose(-1,-2)+states[:,:,None,:3]
        uv,depth=project(obj)
        dist=(self.grid[None,None,:,None]-uv[:,:,None]).square().sum(-1)
        f=(-.5*dist/.72**2).exp()*(depth[:,:,None]>.08)
        f=f/(f.square().sum(-1,True)+1e-8).sqrt().clamp_min(1.)
        return f*(1-self.arm[:,start:start+t,:,None])

    def exclusion(self,states,start):
        # 128 asset surface samples projected at the corrected pose, not GT.
        # Both masks are [B,T,300] on the visual token grid (one cell is 16px).
        b,t,_=states.shape
        R=states[:,:,3:12].reshape(b,t,3,3)
        xyz=self.points[:,None]@R.transpose(-1,-2)+states[:,:,None,:3]
        uv,z=project(xyz)
        valid=(z>.08)&(uv[...,0].abs()<10)&(uv[...,1].abs()<7.5)
        d2=(self.grid[None,None,:,None]-uv[:,:,None]).square().sum(-1)
        d=d2.masked_fill(~valid[:,:,None],1e4).amin(-1).clamp_min(1e-10).sqrt()
        # Conservative historical surface footprint, excluding projected arm.
        # Leave a one-cell buffer, then ramp suppression to full over one cell.
        mask=(1.-d).clamp(0,1)
        arm=self.arm[:,start:start+t]
        occlusion=(mask*arm).sum(-1)/mask.sum(-1).clamp_min(1e-6)
        pads=self.pads[:,::4][:,start:start+t].flatten(2,3)
        gap=torch.linalg.vector_norm(xyz[:,:,:,None]-pads[:,:,None],dim=-1).amin((-1,-2))
        # Proximity to commanded pad centres is a contact proxy; soften both
        # endpoints when close or heavily obscured, without consulting labels.
        proximity=(1.-gap/.03).clamp(0,1)
        trust=(1.-.5*torch.maximum(proximity,occlusion))[...,None]
        return (d-1.).clamp(0,1)*trust,mask*(1.-arm)*trust

    def forward(self,x,start=0,past=0,commit=False):
        b,n,d=x.shape
        t=n//300
        if self.training and getattr(self,'probe',False):self.probe_features=x
        states=self.advance(x,start,commit)
        with torch.autocast('cuda',enabled=False):
            now=self.correspondence(states,start)
        refs=now
        if past:
            assert self.old is not None and past<=start
            # Same one-frame sink as streaming MiniWorld. Non-sink keys slide.
            history=self.old if start==past else torch.cat([self.old[:,:1],self.old[:,start-past+1:]],1)
            refs=torch.cat([history,now],1)
            assert refs.size(1)==t+past
        if commit:
            self.old=now if self.old is None else torch.cat([self.old,now],1)
        # Local visual queries read explicit state tokens. The second (null)
        # token allows the network to suppress unrelated state information.
        q=self.to_q(x).reshape(b,t,300,64)
        k,v=self.to_kv(normalized(states)).chunk(2,-1)
        alpha=((q*k[:,:,None]).sum(-1,True)/8.).sigmoid()
        gate=now.square().sum(-1,True).clamp_max(1)
        update=self.write((gate*alpha*v[:,:,None]).to(q.dtype)).reshape_as(x)
        if self.training:self.coverage=gate.detach().mean()
        pq=now.flatten(1,2)*self.bias
        pk=refs.flatten(1,2)
        if self.negative_bias:
            with torch.autocast('cuda',enabled=False):
                outside,source=self.exclusion(states,start)
                keys=source
                if past:
                    kept=self.old_source if start==past else torch.cat([self.old_source[:,:1],self.old_source[:,start-past+1:]],1)
                    keys=torch.cat([kept,source],1)
                if commit:
                    self.old_source=source if self.old_source is None else torch.cat([self.old_source,source],1)
                nq,nk=negative_factors(outside,keys,self.negative_bias)
                pq=torch.cat([pq,nq],-1)
                pk=torch.cat([pk,nk],-1)
        return x+update.to(x.dtype),(pq,pk)

def verify_gradients(dual,flow):
    # Only used by a single-rank memory pilot.
    x=dual.probe_features
    base,fg=torch.autograd.grad(flow,(x,dual.correction.weight),retain_graph=True)
    aux,ag=torch.autograd.grad(dual.state_loss,(x,dual.correction.weight),retain_graph=True)
    values=[float(a.float().norm()) for a in (base,aux,fg,ag)]
    print('[Probe] flow16 state16 flow_correction state_correction',values,flush=True)
