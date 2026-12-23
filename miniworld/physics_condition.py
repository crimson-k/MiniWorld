"""D1 and D2 use the same default-contact rollout. No fitted PointWorld features.

Each cache file is produced by PointWorld/evaluation/cache_default_contact.py.
No label, actual joint trajectory or GT object pose enters the network.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 'single0_default_contact_24_v1'
DIGEST = '1356431e98a4b11aa644d0972dad5fd8ef88ed463e5c03cde10dc57db3e385f3'
VARIANTS = ('physx18','physx_mask')

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def motion_features(pose):
    # World XYZ meters and PhysX WXYZ -> camera XYZ, changes, 6D rotations.
    x,y,z = pose[:,:3].T
    pos = np.stack((x+.032,-.8*y-.6*z+.45,.6*y-.8*z+1.35),axis=-1)
    uv = (pos[:,:2]/pos[:,2:].clip(.1)*358.64218 + [160.,120.])/16.
    w,x,y,z = (pose[:,3:] / np.linalg.norm(pose[:,3:],axis=-1,keepdims=True)).T
    r = np.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y),
                  2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)),axis=-1)
    prev = np.maximum(np.arange(len(pose))-4,0)
    attr = np.c_[(pos-[0,0,.65])*5,(pos-pos[:1])*8,(pos-pos[prev])*40,r,r-r[:1],r-r[prev]]
    out = np.c_[uv,uv[prev],np.broadcast_to(uv[:1],uv.shape),np.clip(attr,-5,5)].astype('f')
    assert out.shape==(len(pose),33) and np.isfinite(out).all()
    return out

class ObjectTrajectory(nn.Module):
    """D1. Inject at zero-based block 17. No use of the D2 silhouettes."""
    def __init__(self,dim):
        super().__init__()
        v,u=torch.meshgrid(torch.arange(15)+.5,torch.arange(20)+.5,indexing='ij')
        self.register_buffer('grid',torch.stack((u,v),-1).reshape(1,1,300,2),persistent=False)
        self.inputs=nn.Linear(34,96)
        self.norm=nn.LayerNorm(96)
        self.proj=nn.Linear(96,dim,bias=False)
        nn.init.zeros_(self.proj.weight)
        self.pending=None

    def condition(self,fields):
        # 27 motion channels + 4 relative coordinates + 3 proximity features.
        with torch.autocast('cuda',enabled=False):
            now,prev,start=fields[:,:,None,:6].float().split(2,-1)
            rel=(self.grid-now)/1.5
            last=(self.grid-prev)/1.5
            def near(dist):
                return torch.exp(-.5*dist.square().sum(-1,keepdim=True))
            a,b,c=near(rel),near(last),near((self.grid-start)/1.5)
            weight=torch.maximum(torch.maximum(a,b),.5*c)
            feat=torch.cat([fields[:,:,None,6:].expand(-1,-1,300,-1),rel.clamp(-3,3),
                            last.clamp(-3,3),a,b,c],-1)
        self.pending=(self.inputs(feat),weight)

    def inject(self,x,offset):
        # Absolute latent offsets, including when KV keys have been discarded.
        feat,weight=self.pending
        b,n,d=x.shape
        end=offset+n//300
        assert n%300==0 and 0<=offset<end<=feat.shape[1]
        h=feat[:,offset:end].reshape(b,n,96)
        y=self.proj(F.silu(self.norm(h)))
        return x+(y*weight[:,offset:end].reshape(b,n,1).to(y.dtype)).to(x.dtype)

class Physics:
    def __init__(self,net,ds,device,variant,split,meta=None):
        assert variant in VARIANTS and split in ('train','test') and ds.commands
        self.variant=variant
        if split=='test':
            assert all(meta[k]==v for k,v in self.signature().items())
        root=Path(os.environ['PHYSX_FORECAST'])
        f=root/'index.json'
        assert sha(f)==DIGEST
        idx=json.loads(f.read_text())
        fk=json.loads((Path(ds.render_root)/'commands.json').read_text())
        assert idx['version']==VERSION and ds.action_digest==idx['stat']==fk['stats']
        self.arrays={}
        for row in ds.episodes:
            key=row['task']+'__'+str(row['episode_index'])
            it=idx['all'][key]
            assert row['split']==split==it['split'] and key not in self.arrays
            assert it['length']==row['raw_length'] and it['cmd']==fk['actions'][key+'.npy']
            path=root/(key+'.npz')
            if sha(path)!=it['sha']:
                raise ValueError('PhysX content mismatch: '+key)
            with np.load(path,allow_pickle=False) as z:
                if variant=='physx18':
                    arr=motion_features(z['pose'])
                else:
                    arr=z['packed']
                    assert arr.shape[1:]==(240,40) and arr.dtype==np.uint8
            assert len(arr)==it['length']
            self.arrays[key]=arr
        with torch.random.fork_rng(devices=[]):
            if variant=='physx18':
                assert len(net.blocks)>17
                net.motion18=ObjectTrajectory(net.vace.patch.out_features).to(device)
            else:
                # D2. An extra mask channel with independent zero weights is
                # equivalent to appending a channel to mask_cam before norm.
                proj=nn.Conv3d(1,64,(4,8,8),stride=(4,8,8),bias=False)
                nn.init.zeros_(proj.weight)
                net.vace.object_mask=proj.to(device)

    def signature(self):
        return dict(variant=self.variant,physx_version=VERSION,physx_digest=DIGEST,
                    physx_input='pose_block18' if self.variant=='physx18' else 'binary_mask_vace')

    def apply(self,net,keys,starts,guide,mask):
        t=guide.shape[2]
        times=4*np.arange(t) if self.variant=='physx18' else np.arange(4*t-3)
        crops=[]
        for k,first in zip(keys,starts,strict=True):
            rows=self.arrays[k]
            assert 0<=first<len(rows)
            crops.append(rows[(first+times).clip(max=len(rows)-1)])
        values=torch.as_tensor(np.stack(crops),device=guide.device)
        if self.variant=='physx18':
            net.vace.condition(guide,mask)
            net.motion18.condition(values)
        else:
            # Transfer 1 bit/pixel and unpack on the destination device.
            shifts=torch.arange(7,-1,-1,dtype=torch.uint8,device=guide.device)
            pixels=((values[...,None]>>shifts)&1).reshape(len(keys),1,4*t-3,240,320)
            net.vace.condition(guide,mask,object_mask=pixels)

    def train_context(self,net,batch,frames,guide,mask):
        paths=[Path(w[0]) for w in batch['windows']]
        keys=[p.parent.name.rsplit('_',1)[0] for p in paths]
        self.apply(net,keys,[int(p.stem) for p in paths],guide,mask)

    def report(self,net):
        layer=net.motion18.proj if self.variant=='physx18' else net.vace.object_mask
        return torch.stack([layer.weight.detach().float().norm(),net.vace.after[0].weight.detach().float().norm()])
