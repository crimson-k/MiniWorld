"""Optional causal foreground-weighted memory. No simulation pose on the read path."""
import torch
import torch.nn.functional as F
from miniworld.object_memory import ObjectMemory

def foreground(z):
    # Estimate visual salience from local contrast relative to the flat table.
    # z: B,48,T,15,20. No time pooling across the predicted chunk.
    b,c,t,h,w=z.shape
    a=z.detach().float().transpose(1,2).reshape(b*t,c,h,w)
    dc=F.avg_pool2d(a,5,1,2,count_include_pad=False)
    energy=(a-dc).square().mean(1,True).sqrt()
    e=energy.flatten(2)
    z0=(e-e.mean(-1,keepdim=True))/e.std(-1,keepdim=True).clamp_min(.001)
    return torch.sigmoid(2*z0).reshape(b,t,h*w)

class LocalMemory(ObjectMemory):
    def _seed(self,first):
        # First visual frame -> 300 spatial latent features -> 16 permanent tokens.
        src=self.input(first.flatten(2).transpose(1,2))+self.spatial
        q=self.queries.expand(len(src),-1,-1)
        self.seed_map=foreground(first)
        bias=(.04+self.seed_map).log().expand(-1,16,-1).repeat_interleave(4,0)
        anchor=self.norm(q+self.extract(q,src,src,attn_mask=bias.to(q.dtype),need_weights=False)[0])
        return torch.cat((anchor,anchor),1)

    def _advance(self,bank,chunk):
        # Read only a completed chunk. Do not learn appearance from arm pixels.
        anchor,old=bank.chunk(2,1)
        length=chunk.size(2)
        arm_keep=self.nonarm[:,self.cursor:self.cursor+length,:,0]
        sal=foreground(chunk)*arm_keep
        self.cursor+=length
        tokens=self.input(chunk.movedim(1,-1).flatten(2,3))+self.spatial
        tokens=tokens.flatten(1,2)
        bias=(.01+sal.flatten(1)).log()[:,None].expand(-1,16,-1).repeat_interleave(4,0)
        evidence=self.refresh(anchor+old,tokens,tokens,attn_mask=bias.to(tokens.dtype),need_weights=False)[0]
        proposal=self.dynamic_norm(anchor+evidence)
        amount=self.mix(torch.cat((old,proposal),dim=-1)).sigmoid()
        self.last_map=sal[:,-1:]
        return torch.cat([anchor,old+amount*(proposal-old)],1)

    def _gate(self,previous,offset,length):
        # Local read gate depends on the anchor and only previously visible features.
        sal=torch.maximum(self.seed_map,previous).view(-1,1,15,20)
        sal=F.max_pool2d(sal,3,1,1).flatten(2).transpose(1,2)[:,None]
        return sal*self.nonarm[:,offset:offset+length]

    def prepare_training(self,first,video,chunk_size,target_offset):
        self.clear();self.cursor=0
        bank=self._seed(first);recon=bank
        self.last_map=self.seed_map
        before=[];gates=[]
        for start in range(0,video.size(2),chunk_size):
            chunk=video[:,:,start:start+chunk_size]
            before.extend([bank]*chunk.size(2))
            gates.append(self._gate(self.last_map,start,chunk.size(2)))
            bank=self._advance(bank,chunk)
            last=4*(start+chunk.size(2)-1)
            recon=torch.where((target_offset>last)[:,None,None],bank,recon)
        self.bank=torch.stack(before,dim=1)
        self.recon_bank=recon[:,None]
        self.keep=torch.cat(gates,dim=1).flatten(1,2)

    def begin_stream(self,first):
        self.cursor=0
        super().begin_stream(first)
        self.map_history={0:self.seed_map}

    def finish_chunk(self,index,clean):
        super().finish_chunk(index,clean)
        self.map_history[index+1]=self.last_map

    def select_window(self,start,end,chunk_size):
        super().select_window(start,end,chunk_size)
        self.keep=torch.cat([self._gate(self.map_history[min(i//chunk_size,self.completed)],i,1)
                             for i in range(start,end)],1).flatten(1,2)

    def read(self,x,index,*,reconstruct=False):
        y=super().read(x,index,reconstruct=reconstruct)
        return y if reconstruct else x+(y-x)*self.keep.to(y.dtype)

def enable_local(mem):
    # Same parameters and optimizer groups as C. No new random draws.
    if not isinstance(mem,ObjectMemory):raise TypeError(type(mem))
    mem.__class__=LocalMemory

def appearance_loss(vae,pred,target,support,clean,arm):
    # B,48,T,15,20. Only offline training targets and visibility weights use GT.
    # First latent has one frame, the others have four. Exclude padding and arm.
    b,c,t,h,w=pred.shape
    s=support.float()
    def reduce4(a):
        return torch.cat([a[:,:1],a[:,1:].reshape(b,t-1,4,-1).mean(2)],dim=1)
    x,y,scale,ok=reduce4(s).unbind(-1)
    X=(torch.arange(w,device=pred.device)+.5)*16
    Y=(torch.arange(h,device=pred.device)+.5)*16
    r2=(x[...,None,None]-X).square()+(y[...,None,None]-Y[:,None]).square()
    weight=torch.exp(-.5*r2/scale[...,None,None].square().clamp_min(1.))
    arm=F.max_pool3d(F.pad(arm.float(),(0,0,0,0,3,0)),(4,16,16))[:,0]
    weight=weight*(1-arm)
    usable=(weight.sum((-2,-1))>.05)&(ok>=.5)&(~clean.bool().reshape(b,t))
    weight=weight/weight.sum((-2,-1),keepdim=True).clamp_min(.05)
    target=target.float()
    with torch.no_grad():
        shift=[(0,0)]+[(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j]
        cand=[];mask=[]
        for dy,dx in shift:
            z=torch.roll(pred.float(),(dy,dx),dims=(-2,-1))
            valid=torch.ones_like(weight)
            if dy:valid[:,:,0 if dy>0 else -1,:]=0
            if dx:valid[:,:,:,0 if dx>0 else -1]=0
            weights=valid*weight
            count=weights.sum((-2,-1))
            err=((z-target).abs().mean(1)*weights).sum((-2,-1))/count.clamp_min(.01)
            cand.append(err.masked_fill(count<.7,1e8));mask.append(valid)
        best=torch.stack(cand).argmin(0)
        ind=torch.arange(h*w,device=pred.device).view(h,w)
        idx=torch.stack([torch.roll(ind,p,(-2,-1)) for p in shift])[best].flatten(2)
        weight=weight*sum((best==i)[...,None,None]*a for i,a in enumerate(mask))
        weight=weight/weight.sum((-2,-1),keepdim=True).clamp_min(.05)
    aligned=pred.float().flatten(3).gather(-1,idx[:,None].expand(-1,c,-1,-1)).reshape_as(pred)
    err=((aligned-target).abs().mean(1)*weight).sum((-2,-1))
    return (err*usable).sum()/usable.sum().clamp_min(1),usable.sum(),((best>0)&usable).sum()

