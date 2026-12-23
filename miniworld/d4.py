"""Frozen MiniWorld B + eight object readers/writers. Only D4 parameters train."""
from pathlib import Path
import json, os, numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .physics_condition import Physics, motion_features, VERSION, DIGEST, sha

def fields(z):
    pose=z['pose'].astype(np.float64)
    feat=motion_features(pose)
    # Relative rotation between consecutive simulator samples in world coordinates.
    a=pose[:,3:]; a/=np.linalg.norm(a,axis=1,keepdims=True)
    b=a[np.arange(len(a))-1]; b[0]=a[0]
    v=b[:,:1]*a[:,1:]-a[:,:1]*b[:,1:]-np.cross(a[:,1:],b[:,1:])
    w=(a*b).sum(-1,keepdims=True)
    norm=np.linalg.norm(v,axis=1,keepdims=True).clip(1e-10)
    omega=2*np.arctan2(norm,abs(w))*np.sign(w)*v/norm/.048
    velocity=np.diff(pose[:,:3],axis=0,prepend=pose[:1,:3])/.048
    # x,y in token units; position, rotation 6D, two causal finite differences.
    kin=np.c_[feat[:,:2],feat[:,6:9],feat[:,15:21],velocity,omega/10].astype('f')
    counts=np.unpackbits(z['packed'],axis=-1).reshape(len(pose),15,16,20,16).sum((2,4)).reshape(-1,300)
    return np.c_[kin,counts.astype('f')]

def location(logits,counts):
    # Full-grid supervision, including when the annotated location misses the
    # local writer window. Never feed the annotated location to the writer.
    logp=logits.float().log_softmax(-1)
    total=counts.sum(-1,keepdim=True)
    ce=-(counts/total.clamp_min(1)*logp).sum(-1)/5.703782474656201
    cells=(counts>=25.6) | ((counts>0)&(counts==counts.amax(-1,keepdim=True)))
    outside=1-(cells*logp.exp()).sum(-1)
    ok=total.squeeze(-1)>0
    return ((ce+outside)*.5*ok).sum()/ok.sum().clamp_min(1)

def sparse(logits):
    scores,idx=logits.topk(8,dim=-1)
    return torch.zeros_like(logits).scatter(-1,idx,scores.softmax(-1))

class ObjectLayer(nn.Module):
    def __init__(self,width,first):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.anchor=nn.Linear(width+5,512)
        self.time=nn.Linear(width,512)
        self.read_key=nn.Linear(width,128,bias=False)
        self.read_query=nn.Linear(512,128)
        self.content=nn.Linear(width,512)
        self.gate=None if first else nn.Linear(1024,512)
        self.kinematics=nn.Sequential(nn.Linear(15,512),nn.SiLU(),nn.Linear(512,512))
        self.mix=nn.TransformerEncoderLayer(512,8,1024,dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.write_key=nn.Linear(width,128,bias=False)
        self.write_query=nn.Linear(512,128)
        self.project=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,width,bias=False))
        self.strength=nn.Linear(512,1)
        self.scale=nn.Parameter(torch.tensor(.01))

    def forward(self,x,emb,ctx,i,start,past,commit):
        b,t,n,d=x.shape
        assert n==300
        kin=ctx.inputs[:,start:start+t,:17]
        h=self.norm(x)
        # Embeddings may be compact in training or repeated per patch in streaming.
        tm=self.time(emb.reshape(b,t,-1,emb.size(-1))[:,:,0])
        if start==0:
            mask=ctx.inputs[:,0,17:]
            den=mask.sum(-1,keepdim=True).clamp_min(1)
            weight=mask/den
            center=weight@ctx.xy
            spread=(weight@ctx.xy.square()-center.square()).clamp_min(0).sqrt()
            appearance=(weight[:,None].to(h.dtype)@h[:,0]).squeeze(1).float()
            anchor=self.anchor(torch.cat([appearance,center.float(),spread.float(),den/76800],-1))
            if commit:ctx.anchors[i]=anchor.detach()
        else:
            anchor=ctx.anchors[i]
        q=anchor[:,None]+tm
        if self.gate is not None:
            q=q+ctx.previous
        logits=(self.read_key(h)@self.read_query(q).unsqueeze(-1)).squeeze(-1).float()*(128**-.5)
        if self.gate is not None:
            logits=logits+F.max_pool2d(ctx.route.reshape(b*t,1,15,20),3,1,1).reshape(b,t,n)
        ctx.route=sparse(logits)
        content=self.content((ctx.route.unsqueeze(-2).to(h.dtype)@h).squeeze(-2))
        if self.gate is not None:
            alpha=self.gate(torch.cat([content,ctx.previous],-1)).sigmoid()
            content=torch.lerp(content,ctx.previous,alpha.to(content.dtype))
        fused=content+q+self.kinematics(kin[:,:,2:])
        if past:
            old=ctx.history[i]
            assert old.shape[1]==start and past<=start
            kept=old if past==start else torch.cat([old[:,:1],old[:,start-past+1:]],1)
            combined=torch.cat([kept,fused],1)
        else:combined=fused
        if commit:
            ctx.history[i]=torch.cat([ctx.history[i],fused.detach()],1) if start else fused.detach()
        # No group attends to a later group, including in teacher-forced windows.
        idx=torch.arange(past+t,device=x.device)//ctx.chunk
        state=self.mix(combined,src_mask=idx[:,None]<idx[None,:])[:,-t:]
        ctx.previous=state
        scores=(self.write_key(h)@self.write_query(state).unsqueeze(-1)).squeeze(-1).float()*(128**-.5)
        inside=(ctx.grid-kin[:,:,None,:2].floor()).abs().amax(-1)<=1
        weights=sparse(scores.masked_fill(~inside,-1e9))*inside
        # Always preserve the anchor frame. No ground-truth motion / mask input.
        if not start:
            weights=weights*ctx.future[:t,None]
        delta=self.project(state)*(self.scale*self.strength(tm).sigmoid())
        if ctx.labels is not None:
            gt=ctx.labels[:,1:]
            ctx.losses.append(torch.stack([location(logits[:,1:],gt),location(scores[:,1:],gt)]))
        return x+(weights[...,None].to(delta.dtype)*delta[:,:,None]).to(x.dtype)

class ReadWrite(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.ModuleList([ObjectLayer(width,i==0) for i in range(8)])
        y,x=torch.meshgrid(torch.arange(15),torch.arange(20),indexing='ij')
        grid=torch.stack([x,y],-1).reshape(300,2).float()
        self.register_buffer('grid',grid,persistent=False)
        self.register_buffer('xy',(grid+.5)/torch.tensor([20.,15.]),persistent=False)
        self.register_buffer('future',torch.arange(512)>0,persistent=False)

    def condition(self,inputs,labels):
        self.inputs=inputs
        self.labels=labels
        self.history={};self.anchors={}

    def forward(self,x,emb,layer,start,past,commit,chunk):
        if not layer:
            self.losses=[]; self.chunk=chunk
        y=self.layers[layer](x.reshape(x.shape[0],-1,300,x.shape[-1]),emb,self,layer,start,past,commit)
        if layer==7:
            self.previous=self.route=None
            if self.labels is not None:
                self.loc=torch.stack(self.losses).mean(0)
        return y.reshape_as(x)

class D4Data(Physics):
    def __init__(self,net,ds,device,split,meta=None):
        if split=='test':
            assert all(meta[k]==v for k,v in self.signature().items())
        root=Path(os.environ['PHYSX_FORECAST'])
        assert sha(root/'index.json')==DIGEST and ds.commands
        idx=json.loads((root/'index.json').read_text())
        fk=json.loads((Path(ds.render_root)/'commands.json').read_text())
        assert idx['version']==VERSION and ds.action_digest==idx['stat']==fk['stats']
        self.labels=None
        if split=='train':
            with np.load(os.environ['D4_LABELS'],allow_pickle=False) as z:
                assert set(z.files)=={k for k,v in idx['all'].items() if v['split']=='train'}
                self.labels={k:z[k] for k in z.files}
        self.arrays={}
        for r in ds.episodes:
            k=r['task']+'__'+str(r['episode_index'])
            it=idx['all'][k]
            assert r['split']==split==it['split'] and it['length']==r['raw_length']
            assert fk['actions'][k+'.npy']==it['cmd']
            path=root/(k+'.npz')
            assert sha(path)==it['sha']
            with np.load(path,allow_pickle=False) as z:
                self.arrays[k]=fields(z)
            assert self.arrays[k].shape==(it['length'],317)
            if self.labels is not None:assert len(self.labels[k])==it['length']
        net.d4=ReadWrite(net.vace.patch.out_features).to(device)

    def signature(self):
        return dict(variant='d4',physx_version=VERSION,physx_digest=DIGEST,
                    frozen_base='B_4000',adapter_blocks=list(range(10,18)),object_dim=512,
                    location_weights=[.3,.3],optimizer='AdamW',lr=1.e-4)

    def apply(self,net,keys,starts,guide,mask):
        net.vace.condition(guide,mask)
        offsets=4*np.arange(guide.shape[2])
        ix=[(first+offsets).clip(max=len(self.arrays[k])-1) for k,first in zip(keys,starts,strict=True)]
        def gather(source):
            return torch.as_tensor(np.stack([source[k][j] for k,j in zip(keys,ix)]),dtype=torch.float32,device=guide.device)
        net.d4.condition(gather(self.arrays),None if self.labels is None else gather(self.labels))

    def report(self,net):
        return net.d4.layers[0].scale.detach().view(1)
