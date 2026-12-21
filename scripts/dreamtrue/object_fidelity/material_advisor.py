"""Learned causal material retrieval inside C, immediately at the end of each denoised chunk.
The query sees its own already completed latent, the observed anchor, and previous model output.
Only the estimated visible foreground receives a bounded correction before VAE decoding.
"""
import torch,json,os
from torch import nn
from torch.nn import functional as F
from emitted_guard import home,load_steward,heatmaps,localize,utility

def conv(x,y,k=3):
    return nn.Sequential(nn.Conv2d(x,y,k,padding=k//2,bias=False),nn.GroupNorm(8,y),nn.SiLU())
class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.f=nn.Sequential(conv(w,w),nn.Conv2d(w,w,3,padding=1,bias=False),nn.GroupNorm(8,w))
        nn.init.constant_(self.f[-1].weight,.28)
    def forward(self,x):return F.silu(x+self.f(x))
def fmt(x):return x.contiguous(memory_format=torch.channels_last)
def visible(mask):
    # Visibility limits writes into objects partly hidden by foreground fingers.
    return (.9*F.max_pool2d(mask[:,0:1],3,1,1)+.75*mask[:,0:1]).clamp(0.,1.)
def select(traces,start,now):
    """Returns six separate past indices. Never consult later groups in the same batch."""
    limit=torch.maximum(start,now-1)
    local=now-start
    anchor=start
    last=limit
    mid=torch.maximum(start,now-4)
    older=torch.maximum(start,now-12)
    q=traces[:,0]
    safe=(q>.89)|((traces[:,4]>.37)&(traces[:,6]>.60)&(traces[:,12]>.64))
    axis=traces[:,1:4]
    extra=[]
    for pos in torch.arange(len(now),device=now.device).split(512):
        a=now[pos]
        s=start[pos]
        allrows=torch.arange(len(traces),device=traces.device)
        # Index support excludes anchors and the last two groups for the two learned slots.
        valid=(allrows[None]>s[:,None])&(allrows[None]<a[:,None]-2)
        known=valid&safe[None]
        dots=axis[a]@axis.T
        distance=(a[:,None]-allrows[None]).abs().float()
        # Old clear and most recent viable orientations are both retained.
        previous=known.float()*(allrows[None]+1)
        old=(previous.max(1).values.long()-1).clamp_min(0)
        target=.69*dots+.29*q[None]+.02*(distance/28.).clamp(0,1)
        target=target.masked_fill(~known,-1.e4)
        best=target.argmax(1)
        valid_old=known.any(1)
        old=torch.where(valid_old,old,s)
        best=torch.where(valid_old,best,s)
        extra.append(torch.stack([old,best],1))
    eligible=torch.cat(extra)
    idx=torch.cat([torch.stack([anchor,last,mid,older],1),eligible],1)
    assert ((idx>=anchor[:,None])&(idx<=limit[:,None])).all()
    return idx
def unique(idx):
    same=idx[:,:,None]==idx[:,None,:]
    return ~same.tril(-1).any(2)

class ReadableMaterial(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Sequential(conv(51,56,1),Block(56),Block(56))
        self.choose=nn.Sequential(nn.Linear(56*3+16*3+1,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,48),
                                  nn.SiLU(),nn.Linear(48,1))
        self.outline=nn.Sequential(conv(51+48+48,96,1),Block(96),Block(96))
        self.kv=nn.Conv2d(56,63+64,1)
        self.query=nn.Conv2d(96,63,1)
        self.logtemp=nn.Parameter(torch.tensor(2.65))
        self.fuse=nn.Sequential(conv(96+64+64,144,1),Block(144),Block(144),Block(144))
        self.restore=nn.Sequential(conv(144+96,112,1),Block(112),nn.Conv2d(112,49,1))
        self.restore[-1].weight.data.mul_(.03)
        nn.init.zeros_(self.restore[-1].bias)
    def forward(self,x,mask,confidence,references,masks,scores,different,mode='all'):
        n,m=references.shape[:2]
        assert m==6 and x.shape==(n,48,15,20)and scores.shape==(n,m,16)
        if mode=='first':
            different=different.clone();different[:,1:]=False
        now=torch.cat((x,mask),1)
        merged=torch.cat((x[:,None],references),1)
        allm=torch.cat((mask[:,None],masks),1)
        codes=self.visual(fmt(torch.cat((merged,allm),2).flatten(0,1)))
        fg=allm[:,:,0].flatten(2).float()
        descriptor=(codes.float().view(n,m+1,56,300)*fg[:,:,None]).sum(3)/fg.sum(2,keepdim=True).clamp_min(.02)
        a=torch.cat([descriptor[:,0],confidence],1)[:,None].expand(-1,m,-1)
        b=torch.cat([descriptor[:,1:],scores],2)
        together=torch.cat([a,b,(a-b).abs(),(a[:,:,57:60]*b[:,:,57:60]).sum(2,True)],2)
        quality=self.choose(together).squeeze(2).float()
        quality=quality.masked_fill(~different,-500.)
        weights=quality.softmax(1)
        # Remove a second path for impermissible sources when running first-only ablation.
        pick=references[:,1] if mode!='first'else references[:,0]
        main=self.outline(fmt(torch.cat([now,x-references[:,0],x-pick],1)))
        q=self.query(main).flatten(2).transpose(1,2)
        q=F.pad(F.normalize(q.float(),dim=-1)*self.logtemp.clamp(2.,3.4).exp(),(0,1),value=1.)
        source=fmt(codes.view(n,m+1,56,15,20)[:,1:].flatten(0,1))
        k,v=self.kv(source).flatten(2).transpose(1,2).view(n,m,300,127).split((63,64),3)
        reliable=masks[:,:,0].flatten(2).float()*.6+masks[:,:,2].flatten(2).float()*.4
        on=.95*(reliable+.001).log()+.78*quality.log_softmax(1)[:,:,None]
        k=torch.cat([F.normalize(k.float(),dim=-1),on[:,:,:,None]],dim=-1)
        def gather(keys,values):
            out=F.scaled_dot_product_attention(q.to(values)[:,None],keys.to(values)[:,None].contiguous(),values[:,None].contiguous(),scale=1.)
            return out[:,0].transpose(1,2).reshape(n,64,15,20)
        read=gather(k.flatten(1,2),v.flatten(1,2))
        base=gather(k[:,0],v[:,0])
        features=self.fuse(fmt(torch.cat([main,read,base],1)))
        z=self.restore(fmt(torch.cat([main,features],1))).float()
        gain=visible(mask)
        delta=.32*z[:,:48]*z[:,48:].sigmoid()*gain
        return delta,quality
def launch_reader(root):
    item=torch.load(home/'material_advisor.pt',map_location='cpu',weights_only=True)
    model=ReadableMaterial();model.load_state_dict(item['net'])
    reader=heatmaps();guard,_=load_steward()
    return model.to('cuda',memory_format=torch.channels_last).requires_grad_(False).eval(),reader,guard
def install(mode,root):
    from miniworld.object_memory import ObjectMemory
    assert mode in ('advisor','anchorread')
    with torch.random.fork_rng(devices=[]):
        model,reader,guard=launch_reader(root)
    seed=ObjectMemory.begin_stream
    commit=ObjectMemory.finish_chunk
    def begin(self,first):
        seed(self,first)
        self.known_first=first[:,:,0].float().clone()
        self.views=[]
    def finish(self,index,clean):
        assert clean.shape[0]==1 and index==self.completed
        x=clean[0].transpose(0,1).float().clone()
        first=self.known_first.expand_as(x)
        previous=torch.cat((self.views[-1][0][-1:]if self.views else first[:1],x[:-1]),0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            mask=localize(reader,x,previous,first)
            confidence,axis,nov=guard(x,previous,first,mask)
            score=torch.cat([utility(confidence)[:,None],axis,nov.sigmoid(),confidence.sigmoid()],1)
        # x and mask here are measured *before* any modification, preventing a patched
        # material from being counted as fresh evidence in subsequent queries.
        self.views.append([x,mask,score])
        X,M,S=[torch.cat(z,0)for z in zip(*self.views)]
        k=torch.arange(len(X)-len(x),len(X),device=x.device)
        which=select(S,torch.zeros_like(k),k)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            delta,q=model(x,mask,score,X[which],M[which],S[which],unique(which),'first'if mode=='anchorread'else'all')
        delta=delta*torch.minimum(torch.ones_like(delta[:,:1]),.18/delta.square().mean(1,True).sqrt().clamp_min(1e-5))
        if index==0:delta[0].zero_()
        nextlatent=(x+delta).to(clean.dtype).transpose(0,1)
        clean[0].copy_(nextlatent)
        if index==0:assert torch.equal(clean[:,:,0].float(),self.known_first)
        choice=which.gather(1,q.argmax(1,keepdim=True))[:,0]
        with (root/'material.jsonl').open('a')as f:
            f.write(json.dumps(dict(chunk=index,mode=mode,sources=choice.tolist(),query=k.tolist(),mean_adjustment=float(delta.square().mean().sqrt())))+'\n')
        commit(self,index,clean)
    ObjectMemory.begin_stream=begin
    ObjectMemory.finish_chunk=finish
