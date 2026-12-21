"""Canonical memory for the head camera. All train-only paths are confined to supervision and writes.
Inputs at deployment: observed image, command-only FK, completed generated latent chunks.
Camera XYZ in metres. Canonical coordinates are in a cube of half extent .176 m, with
the local origin of the tracked rigid body. No simulator asset indices are used.
"""
from pathlib import Path
import json, hashlib
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

VERSION='canonical_rgb_fk14_v1'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

class Packets:
    def __init__(self,path,dataset,split):
        self.root=Path(path)
        self.split=split
        config=json.loads((self.root/'manifest.json').read_text())
        assert dataset.commands and dataset.action_digest==config['stats']
        self.parents=config['parents']
        self.table={}
        for r in dataset.episodes:
            name=r['task']+'__'+str(r['episode_index'])
            n,action,packet=config[split][name]
            assert split==r['split'] and n==r['raw_length'] and digest(dataset.root/r['action'])==action
            self.table[name]=(n,packet)
        self.cache={}

    def read(self,k):
        if k not in self.cache:
            p=self.root/self.split/(k+'.npz')
            n,s=self.table[k]
            assert s==digest(p)
            with np.load(p,allow_pickle=False) as f:
                assert set(f.files)=={'anchor','center','pose','corner'} and f['pose'].shape==(n,12)
                self.cache[k]={i:f[i] for i in f.files}
        return self.cache[k]

    def inputs(self,keys,starts,t,device):
        a,p=[],[]
        for k,s in zip(keys,starts):
            d=self.read(k)
            a.append(d['anchor'])
            idx=(s+np.arange(t)*4).clip(max=len(d['pose'])-1)
            p.append(d['pose'][idx])
        return (torch.as_tensor(np.stack(a),device=device).float()/255.,
                torch.as_tensor(np.stack(p),device=device).float())

    def supervision(self,keys,starts,step,device):
        assert self.split=='train'
        packs=[]
        for name,start in zip(keys,starts):
            with np.load(self.root/'labels'/(name+'.npz'),allow_pickle=False) as z:
                valid=(z['frame']>=start)&(z['frame']<=start+124)
                quality=z['quality']
                cand=np.flatnonzero(valid & (quality>.35) & (z['frame']>0))
                if len(cand)==0:cand=np.flatnonzero(valid & (z['frame']>0))
                # Current targets are accessed after the memory read. Never copy a target to a pre-read field.
                i=int(cand[step%len(cand)]) if len(cand) else 0
                packs.append([z['scene'],z['basis'],z['nocs'],z['points'][i],z['direction'][i],
                              quality[i] if len(cand) else 0.,z['frame'][i]])
        return [torch.as_tensor(np.stack(v),device=device).float() for v in zip(*packs)]

    def window(self,windows,t,step,device):
        paths=[Path(w[0]) for w in windows]
        keys=[p.parent.name.rsplit('_',1)[0] for p in paths]
        starts=[int(p.stem) for p in paths]
        return self.inputs(keys,starts,t,device),self.supervision(keys,starts,step,device)

def rotation(x):
    a,b=x.float().chunk(2,-1)
    a=F.normalize(a,dim=-1)
    b=F.normalize(b-(b*a).sum(-1,True)*a,dim=-1)
    return torch.stack((a,b,torch.cross(a,b,dim=-1)),-1)

class CanonicalMemory(nn.Module):
    """Per scene: six directional surface point sets with independent occupancy and colour evidence.
    The scene number is only a write address and an exclusion mask at train time.
    During evaluation only visual keys are used. No cross-trajectory mutation.
    """
    def __init__(self,dim):
        super().__init__()
        self.register_buffer("photos",torch.zeros(240,5,16,16))
        self.register_buffer("clouds",torch.zeros(240,6,512,6,dtype=torch.float16))
        self.register_buffer("normals",torch.zeros(240,6,3))
        self.register_buffer("quality",torch.zeros(240,6))
        self.register_buffer("counts",torch.zeros(240,6,dtype=torch.int32))
        self.register_buffer("writes",torch.zeros((),dtype=torch.long))
        u=torch.linspace(-1.,1.,32)
        self.register_buffer('uv',torch.stack(torch.meshgrid(u,u,indexing='xy'))[None],persistent=False)
        self.encode=nn.Sequential(nn.Conv2d(7,48,5,2,2),nn.GroupNorm(6,48),nn.SiLU(),
                      nn.Conv2d(48,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,1,1))
        self.spatial=nn.TransformerEncoderLayer(64,4,128,dropout=0.,batch_first=True,norm_first=True)
        self.maps=nn.Sequential(nn.Conv2d(128,64,3,1,1),nn.SiLU(),nn.Conv2d(64,4,1))
        self.orient=nn.Sequential(nn.Linear(64*16,160),nn.SiLU(),nn.Linear(160,6))
        self.shape_key=nn.Sequential(nn.Linear(512,96),nn.SiLU(),nn.Linear(96,48))
        self.color_key=nn.Sequential(nn.Linear(768,128),nn.SiLU(),nn.Linear(128,64))
        self.material=nn.Sequential(nn.Linear(9,64),nn.SiLU(),nn.Linear(64,16))
        self.rebuild=nn.Sequential(nn.Linear(16+3+3+3,64),nn.SiLU(),nn.Linear(64,4))
        # [B,T,60,80,22] -> [B,T,15,20,96]. No normalization across time.
        self.project=nn.Sequential(nn.Conv2d(22,96,4,4,bias=False),nn.SiLU(),nn.Conv2d(96,96,1,bias=False))
        self.query=nn.Linear(dim,48,bias=False)
        self.keys=nn.Linear(96,48,bias=False)
        self.out=nn.Linear(96,dim,bias=False)
        self.hist=nn.Sequential(nn.Linear(48,96),nn.SiLU(),nn.Linear(96,96,bias=False))
        self.trust=nn.Sequential(nn.Linear(48+3,32),nn.SiLU(),nn.Linear(32,1))
        self.pending=None

    def describe(self,x):
        a=x[:,3:4]
        g=self.shape_key(x[:,3:].flatten(1)).float()
        b=self.color_key((a*x[:,:3]).flatten(1)).float()
        color=(x[:,:3]*a).sum((2,3))/a.sum((2,3)).clamp_min(.01)
        return F.normalize(g,dim=-1),F.normalize(b,dim=-1),color

    def lookup(self,ref,exclude):
        # Exclude both the queried episode and every perturbation of its source scene.
        b=len(ref)
        thumb=F.avg_pool2d(ref,8)
        g,c,tone=self.describe(torch.cat((thumb,self.photos),0))
        sg=g[:b]@g[b:].T
        sc=c[:b]@c[b:].T
        color=torch.cdist(tone[:b],tone[b:])
        live=self.quality.amax(1)>0
        valid=live[None].expand(b,-1)
        if exclude is not None:
            valid=valid & (torch.arange(240,device=g.device)[None]!=exclude[:,None])
        # Separate shape and material rankings. No hard identity fallback to an unobserved item.
        scores=torch.stack((sg, .32*sg+.68*sc-.55*color),1).float()
        top=scores.masked_fill(~valid[:,None],-1e4).topk(2,dim=2)
        idx=top.indices.flatten(1)
        present=valid.gather(1,idx)
        w=F.softmax(14*top.values,dim=-1)*torch.sigmoid(12*(top.values-.56))
        strength=w.flatten(1)*present
        if self.training:
            assert exclude is not None
            self.indices=idx
            self.selected=present
        cloud=self.clouds[idx].float()
        quality=self.quality[idx]
        direction=self.normals[idx]
        return cloud,quality,direction,strength,thumb

    def encode_first(self,x):
        h=F.avg_pool2d(x,4)
        mask=h[:,3:4]
        z=self.encode(torch.cat(((x[:,:3]-.5)*x[:,3:4],x[:,3:5],
                               F.interpolate(self.uv.expand(len(x),-1,-1,-1),scale_factor=4)),1))
        tokens=F.avg_pool2d(z,4).flatten(2).transpose(1,2)
        # A 32x32 local map plus an 8x8 global spatial transformer.
        context=self.spatial(tokens).transpose(1,2).reshape(len(z),64,8,8)
        xyzq=self.maps(torch.cat((z,F.interpolate(context,scale_factor=4,mode='bilinear')),1)).float()
        basis=rotation(self.orient(F.avg_pool2d(context,2).flatten(1)))
        return xyzq[:,:3].tanh(),xyzq[:,3:],basis,h[:,:3],mask

    def points(self,ref,exclude):
        xyz,cert,basis,rgb,mask=self.encode_first(ref)
        clouds,quality,direction,match,thumb=self.lookup(ref,exclude)
        b=len(ref)
        # Keep views separate instead of averaging front/back. Sample 96 points from each saved view.
        stored=clouds[:,:,:,:96].flatten(1,3)
        weight=(match[:,:,None]*quality).unsqueeze(-1).expand(-1,-1,-1,96).flatten(1)
        colormatch=weight.clone()
        colormatch[:,:2*6*96]=0.
        v=direction[:,:,:,None].expand(-1,-1,-1,96,-1).flatten(1,3)
        # Geometry donors carry no texture. The current instance always supplies its own first-view features.
        local=torch.cat((xyz,rgb),1).flatten(2).transpose(1,2)
        current=(mask*cert.sigmoid()).flatten(1)
        look=-basis[:,2:3].expand(-1,1024,-1)
        v=torch.cat((look,v),1)
        q=torch.cat((current,weight),1)
        app=torch.cat((current,colormatch),1)
        pts=torch.cat((local,stored),1)
        px=pts[:,:,:3]
        colors=pts[:,:,3:]*(app>0).unsqueeze(-1)
        features=self.material(torch.cat([px,colors,v],2)).float()
        return (px,colors,features,q,app,v),basis,(xyz,cert,thumb)

    def render(self,pack,basis,pose,mask):
        # Project 3-D surfels into each 4-frame VAE group's endpoint. Visibility from FK is a soft cue.
        xyz,color,feat,q,app,view=pack
        b,t=pose.shape[:2]
        rot=pose[:,:,3:].reshape(b,t,3,3)@basis[:,None]
        pos=pose[:,:,:3]
        eye=F.normalize((-pos[:,:,None,:]@rot).squeeze(2),dim=-1)
        direct=(eye@view.transpose(1,2)).clamp(-1.,1.)
        cam=(xyz[:,None]*.176)@rot.transpose(-1,-2)+pos[:,:,None]
        uv=cam[...,:2]/cam[...,2:].clamp_min(.1)*89.660545+cam.new_tensor([39.5,29.5])
        z=(cam[...,2]-pos[:,:,None,2]).clamp(-.18,.18)
        prob=q[:,None]*torch.exp(-18.*z)*(direct+.25).clamp(.02,1.)
        tex=app[:,None]*(direct+.15).clamp(0.,1.)
        inside=(uv[...,0]>=0)&(uv[...,0]<79)&(uv[...,1]>=0)&(uv[...,1]<59)&(cam[...,2]>.1)
        prob=prob*inside
        u=uv.floor().long()
        d=uv-u
        feature=torch.cat([feat[:,None].expand(-1,t,-1,-1),color[:,None]*tex[...,None],
                           z[...,None]*8.,tex[...,None],torch.ones_like(z[...,None])],-1)
        result=feature.new_zeros((b,t,4800,22))
        for iy in range(2):
            for ix in range(2):
                w=(d[...,0] if ix else 1-d[...,0])*(d[...,1] if iy else 1-d[...,1])*prob
                location=((u[...,1]+iy)*80+u[...,0]+ix).clamp(0,4799)
                # Inference reductions must be repeatable when only a future command changes.
                before=torch.are_deterministic_algorithms_enabled()
                warn=torch.is_deterministic_algorithms_warn_only_enabled()
                if not self.training: torch.use_deterministic_algorithms(True)
                try:
                    result.scatter_add_(2,location[...,None].expand_as(feature),w[...,None]*feature)
                finally:
                    if not self.training: torch.use_deterministic_algorithms(before,warn_only=warn)
        strength=result[...,21:22]
        norm=result/(strength+.1)
        support=norm[...,21].reshape(b*t,1,60,80)
        coverage=F.max_pool2d(support,4,4)
        arm=F.avg_pool2d(mask[:,0,::4].flatten(0,1)[:,None].float(),16)
        visible=coverage*(1.-.8*arm)
        signal=self.project(norm.reshape(b*t,60,80,22).permute(0,3,1,2)).flatten(2).transpose(1,2)
        return signal.reshape(b,t,300,96),visible.reshape(b,t,300),eye

    def history(self,z):
        # This sample alone. At 24 rounds / 6 per block only chunks >=4 chunks behind are fully available.
        b,t=self.alpha.shape[:2]
        a=self.alpha[:,:z.size(2)].detach()
        val=z.detach().float().permute(0,2,3,4,1).flatten(2,3)
        local=(a[...,None]*val).sum(2)/a.sum(2,True).clamp_min(.1)
        ori=self.eye[:,:z.size(2)]
        quality=self.trust(torch.cat((local,ori),-1)).float().sigmoid().squeeze(-1)*a.amax(-1)
        lag=torch.arange(t,device=z.device)[:,None]//2-torch.arange(z.size(2),device=z.device)[None,:]//2
        w=(self.eye@ori.transpose(1,2)*4.-lag.clamp_min(0)*.14).masked_fill(lag<4,-1e4)
        w=w.softmax(-1)*(lag>=4)*quality[:,None]
        return w@self.hist(local).float()

    def prepare(self,packet,mask,labels=None,history=None):
        ref,pose=packet
        assert (labels is not None)==self.training
        # Only the source scene exclusion index is used here; object targets are below the read.
        cloud,basis,pred=self.points(ref,labels[0].long() if self.training else None)
        with torch.autocast('cuda',enabled=False):
            signal,self.alpha,self.eye=self.render(cloud,basis,pose.float(),mask)
        self.signal=signal
        self.recent=self.history(history) if history is not None else torch.zeros_like(signal[:,:,0])
        if self.training:
            self.aux=self.objectives(cloud,basis,pred,labels)

    def inject(self,ctx,offset=0):
        # 15x20 per time group. Query comes from the same local VACE token.
        sl=slice(offset,offset+ctx.shape[1])
        signal=self.signal[:,sl]+self.recent[:,sl,None]
        score=(self.query(ctx)*self.keys(signal)).sum(-1,True)/48**.5
        return ctx+self.out(signal)*self.alpha[:,sl,:,None]*(.5+score.sigmoid())

    @torch.no_grad()
    def complete(self,z):
        assert not self.training
        self.recent=self.history(z)
    
    def objectives(self,pack,basis,pred,labels):
        xyz,cert,thumb=pred
        scene,rotation_gt,nocs,target,view,quality,frame=labels
        weight=nocs[:,3:]
        corr=((xyz-nocs[:,:3]).abs()*weight).sum()/weight.sum().clamp_min(1.)/3.
        corr=corr+.25*F.binary_cross_entropy_with_logits(cert,weight)+.2*F.smooth_l1_loss(basis,rotation_gt)
        # Query a held-out set of canonical surface positions. Target colour is used only in the loss.
        pos,color,features,occ,app,angles=pack
        sample=target[:,::4,:3]
        with torch.autocast('cuda',enabled=False):
            dist=torch.cdist(sample,pos).square()
            similarity=(angles*view[:,None]).sum(-1)
            vis=app*(.15+.85*similarity.clamp(0.,1.))
            logits=-dist*130.+vis.clamp_min(1e-8).log()[:,None]
            attn=logits.masked_fill(vis[:,None]<=0,-1e4).softmax(-1)
            code=attn@features
            rgb=attn@color
        residual=self.rebuild(torch.cat([code,sample,rgb,view[:,None].expand_as(sample)],-1)).float()
        value=rgb+.35*residual[:,:,:3].tanh()
        err=(value-target[:,::4,3:]).abs().mean(-1)
        recon=((err+.05*(residual[:,:,3].sigmoid()-torch.exp(-6.*err.detach())).square()).mean(1)*quality).sum()/quality.sum().clamp_min(1.)
        self.pending=scene.long(),thumb.detach(),target,view,quality
        return recon,corr

    @torch.no_grad()
    def publish(self):
        # Write only after backprop. First view is an RGB identity key, never a future observation.
        assert self.training
        scene,thumb,target,view,quality=self.pending
        self.pending=None
        for i in range(len(scene)):
            k=scene[i:i+1]
            q=self.quality[k]
            match=(self.normals[k]*view[i]).sum(-1)
            similarity=match.masked_fill(q<=0,-2)
            j=torch.where(similarity.amax(1)>.91,similarity.argmax(1),q.argmin(1))
            ok=(quality[i]>.52)&(quality[i]>=self.quality[k,j]-.015)
            self.photos[k]=torch.where(ok[:,None,None,None],thumb[i],self.photos[k])
            self.clouds[k,j]=torch.where(ok[:,None,None],target[i].half(),self.clouds[k,j])
            self.normals[k,j]=torch.where(ok[:,None],view[i],self.normals[k,j])
            self.quality[k,j]=torch.where(ok,quality[i],self.quality[k,j])
            self.counts[k,j]+=ok.int()
            self.writes.add_(ok.long().sum())
        self.signal=self.recent=self.eye=self.alpha=self.aux=None
