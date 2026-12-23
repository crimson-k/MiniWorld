"""D3. A persistent object-space appearance field, built only from episode frame zero.
The first camera frame supplies color, the command-only simulation supplies the poses.
Render every RGB frame first, then pack four frames per latent. No predicted video,
DiT activations, or ground truth motion is an input to the appearance projection.
"""
import json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .physics_condition import Physics, sha, VERSION, DIGEST
from .physx_transport import SURFACES, geometry, load_surfaces

CLOUDS='13fcf15b408f66ee3821dc55e81d116c67e69bb5d95d41c4ce01efd4c4f2d33f'

@torch.no_grad()
def project(points,transforms,inv,arm):
    # [B,N,6] positions/normals in object coordinates, [B,F,3,4] object->camera.
    # Project every point forward. A stable index breaks ties at equal depth.
    b,n,_=points.shape
    t=transforms.shape[1]
    assert inv.shape==(b,t,60,80) and arm.shape==(b,1,t,240,320)
    R=transforms[...,:3].transpose(-1,-2)
    xyz=points[:,None,:,:3]@R+transforms[...,3].unsqueeze(2)
    front=((points[:,None,:,3:]@R)*xyz).sum(-1)<0
    z=xyz[...,2]
    uv=xyz[...,:2]/z.clamp_min(.005)[...,None]*179.32109
    u,v=(uv+uv.new_tensor([80,60])).floor().long().unbind(-1)
    good=front&(z>.005)&(u>=0)&(u<160)&(v>=0)&(v<120)
    # Also check against the complete projected body. A hidden point cannot
    # paint the reverse side merely because no nearer colored point exists.
    at=(v//2*80+u//2).clamp(0,4799)
    ref=inv.flatten(2).gather(2,at)
    good &= (ref>0)&((z-ref.clamp_min(.1).reciprocal()).abs()<=.008)
    ids=(v*160+u).clamp(0,19199)
    ix=torch.arange(n,device=z.device)
    packed=(z*100000).round().long()*n+ix
    empty=torch.iinfo(torch.int64).max
    nearest=torch.full((b,t,19200),empty,dtype=torch.long,device=z.device)
    nearest.scatter_reduce_(2,ids,packed.masked_fill(~good,empty),reduce='amin')
    occ=F.max_pool2d(arm[:,0].float(),2,2)>0
    on_object=(inv>0).repeat_interleave(2,-2).repeat_interleave(2,-1)&~occ
    observed=(nearest!=empty)&on_object.flatten(2)
    # 0 background/arm; 1 object surface not observed in the reference.
    return torch.where(observed,nearest%n+2,on_object.flatten(2).long())

class FirstViewAppearance(nn.Module):
    def __init__(self,dim):
        super().__init__()
        # Local position, normal and a masked RGB+validity patch from frame 0.
        self.encode=nn.Sequential(nn.Linear(6+36,64),nn.SiLU(),nn.Linear(64,11))
        # Each 16x16 image patch contains 8x8 rendered features at half resolution.
        self.spatial=nn.Sequential(nn.Linear(8*8*16,128,bias=False),nn.SiLU())
        self.temporal=nn.Linear(4*128,dim,bias=False)
        nn.init.zeros_(self.temporal.weight)
        self.context=self.routes=None

    def point_features(self,points,patch):
        # Learned local appearance plus explicit reference RGB and two validity bits.
        p=patch.float()/255
        x=torch.cat([points[...,:3]*10,points[...,3:],p.flatten(2)],-1)
        appearance=self.encode(x)
        rgb=p[:,:,:3,1,1]*2-1
        attrs=torch.cat((rgb,torch.ones_like(rgb[...,:2])),-1).to(appearance.dtype)
        valid=torch.cat([appearance,attrs],-1)
        fill=valid.new_zeros((len(valid),2,16))
        fill[:,1,-2]=1
        return torch.cat([fill,valid],1)

    def render(self,points,patch,transforms,inv,arm):
        # The lookup is geometric. Gradients flow into the reference encoder.
        bank=self.point_features(points,patch)
        b,t=inv.shape[:2]
        with torch.autocast('cuda',enabled=False):
            keys=project(points,transforms,inv,arm)
            keys=keys+torch.arange(b,device=points.device)[:,None,None]*bank.shape[1]
        maps=F.embedding(keys,bank.flatten(0,1)).reshape(b,t,15,8,20,8,16)
        return maps

    def condition(self,points,patch,transforms,inv,arm):
        # Keep the physics-derived correspondence attention, independent of the
        # image encoder. The first-view feature map goes directly to DiT input.
        with torch.autocast('cuda',enabled=False):
            self.routes=geometry(inv[:,::4],transforms[:,::4],arm)[:4]
        b,t=inv.shape[:2]
        maps=self.render(points,patch,transforms,inv,arm)
        per_frame=self.spatial(maps.transpose(3,4).reshape(b,t,300,-1))
        padded=F.pad(per_frame,(0,0,0,0,3,0))
        groups=padded.reshape(b,(t+3)//4,4,300,128).transpose(2,3).flatten(3)
        self.context=self.temporal(groups)

    def window(self,start,count):
        assert 0<=start and start+count<=self.context.shape[1]
        return tuple(a[:,start:start+count] for a in self.routes)

    def inject(self,x,start):
        count=x.shape[1]//300
        return x+self.context[:,start:start+count].flatten(1,2).to(x.dtype)

class FirstViewData(Physics):
    def __init__(self,net,ds,device,split,meta=None):
        if split=='test':
            assert all(meta[k]==v for k,v in self.signature().items())
        self.data=load_surfaces(ds,split)
        cache=Path(os.environ['PHYSX_FORECAST']).parent/'physx_firstview_v1'
        assert sha(cache/'index.json')==CLOUDS
        refs=json.loads((cache/'index.json').read_text())
        assert refs['eyes']==SURFACES
        self.clouds={}
        for key in self.data:
            file=cache/(key+'.npz')
            assert sha(file)==refs['files'][key]
            with np.load(file,allow_pickle=False)as z:
                self.clouds[key]=(z['points'],z['texture'])
        with torch.random.fork_rng(devices=[]):
            net.firstview=FirstViewAppearance(net.vace.patch.out_features).to(device)

    def signature(self):
        return dict(variant='physx_firstview',physx_version=VERSION,physx_digest=DIGEST,
                    physx_input='frame0_cloud_rgb_se3_dit_input_attn18',surface_digest=SURFACES,
                    reference_sha=CLOUDS,split_velocity_head=False)

    def apply(self,net,keys,starts,guide,mask):
        net.vace.condition(guide,mask)
        n=max(len(self.clouds[k][0])for k in keys)
        points=np.zeros((len(keys),n,6),dtype='f')
        patches=np.zeros((len(keys),n,4,3,3),dtype='uint8')
        clips=[]
        for i,(key,start) in enumerate(zip(keys,starts,strict=True)):
            p,m=self.clouds[key]
            points[i,:len(p)]=p
            patches[i,:len(p)]=m
            inv,tf=self.data[key]
            ids=(start+np.arange(guide.shape[2]*4-3)).clip(max=len(inv)-1)
            clips.append((tf[ids],inv[ids]))
        transforms,inv=[torch.as_tensor(np.stack(x),device=guide.device,dtype=torch.float32)for x in zip(*clips)]
        net.firstview.condition(torch.as_tensor(points,device=guide.device),torch.as_tensor(patches,device=guide.device),
                                transforms,inv,mask)

    def report(self,net):
        return torch.stack([net.firstview.temporal.weight.detach().float().norm(),
                            net.vace.after[0].weight.detach().float().norm()])
