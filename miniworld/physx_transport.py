"""D3: surface correspondence attention in MiniWorld. Rigid motion comes from default-contact PhysX."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .physics_condition import sha, DIGEST, VERSION, Physics

SURFACES='94a26ee34a4598fda3d8921f932e0a3d46983e9538596e2c5a2b7f4e12ccd5eb'

def tiles(a):
    # 60 x 80 depth samples -> 15 x 20 tokens, 16 samples each.
    b,t,h,w=a.shape
    return a.reshape(b,t,15,4,20,4).transpose(3,4).reshape(b,t,300,16)

@torch.no_grad()
def geometry(inv,tf,arm):
    """Project each visible target point back to the same local 3D surface at
    t-1 and at the first time in this window. Returns independent source token
    indices and weights. Unmatched/disoccluded points keep normal attention.
    """
    b,t,h,w=inv.shape
    assert (h,w)==(60,80) and arm.shape==(b,1,4*t-3,240,320)
    device=inv.device
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    rays=torch.stack(((x-39.5)/89.660545,(y-29.5)/89.660545,torch.ones_like(x)),-1).float()
    R=tf[...,:3]
    centre=tf[...,3].unsqueeze(2)
    points=rays.reshape(1,1,-1,3)/inv.reshape(b,t,-1,1).clamp_min(.1)
    local=(points-centre)@R
    # Conservative visibility: never write into subtiles occupied by the arm.
    hidden=F.max_pool2d(arm[:,0,::4].float(),4,4)>0
    visible=(inv>0)&~hidden
    foreground=tiles(visible).float()
    cover=foreground.mean(-1,keepdim=True)
    xyz=local.reshape(b,t,h,w,3)*visible[...,None]
    attr=torch.cat([foreground]+[tiles(c)*10 for c in xyz.unbind(-1)],-1)
    times=torch.arange(t,device=device)
    def project(src):
        p=local@R[:,src].transpose(-1,-2)+centre[:,src]
        depth=p[...,2]
        uv=p[...,:2]/depth.clamp_min(.005)[...,None]*89.660545
        u,v=(uv+uv.new_tensor([40,30])).floor().long().unbind(-1)
        good=(u>=0)&(u<w)&(v>=0)&(v<h)&(depth>.005)
        idx=(u+w*v).clamp(0,h*w-1)
        ref=inv[:,src].flatten(2).gather(2,idx)
        # z-buffer test in meters, allowing for pixel centre quantization.
        good &= visible.flatten(2) & visible[:,src].flatten(2).gather(2,idx)
        good &= (depth-1/ref.clamp_min(.1)).abs()<=.008
        good &= (times!=src)[None,:,None]
        ids=tiles(((v//4)*20+u//4).clamp(0,299).view(b,t,h,w))
        valid=tiles(good.view(b,t,h,w))
        # Keep the two dominant matching tokens from each source, weighted by area.
        count=torch.zeros((b,t,300,300),device=device)
        count.scatter_add_(-1,ids,valid.float())
        weights,indices=count.topk(2,dim=-1)
        return indices,weights,valid
    pi,pw,pv=project((times-1).clamp_min(0))
    ai,aw,av=project(torch.zeros_like(times))
    overlap=(pv|av).float().mean(-1,keepdim=True)
    scale=overlap/(pw+aw).sum(-1,keepdim=True).clamp_min(1)
    return pi,ai,pw*scale,aw*scale,cover,attr

def transport_values(values,routes):
    """V is [B,H,(cached+current)*300,D]. The first frame is a KV sink.
    For a sliding window use the nearest cached predecessor, never RoPE time.
    """
    pi,ai,pw,aw=routes[:4]
    b,t,s,k=pi.shape
    b0,h,n,d=values.shape
    assert b0==b and s==300 and n%s==0
    offset=n//s-t
    assert offset>=0
    prev=(torch.arange(t,device=values.device)+offset-1).clamp_min(0)
    bank=values.transpose(1,2).reshape(b,n,h*d)
    def read(i):
        return bank.gather(1,i.reshape(b,t*s,1).expand(-1,-1,h*d))
    sample=0
    for j in range(k):
        p=read(pi[...,j]+prev[None,:,None]*s)
        a=read(ai[...,j])
        sample=sample+p*pw[...,j:j+1].reshape(b,t*s,1).to(p.dtype)+a*aw[...,j:j+1].reshape(b,t*s,1).to(a.dtype)
    mass=(pw+aw).sum(-1).reshape(b,t*s,1).clamp(0,1)
    return sample,mass

def load_surfaces(ds,split):
    assert ds.commands and split in ('train','test')
    root=Path(os.environ['PHYSX_FORECAST'])
    cache=root.parent/'physx_surface_depth_v1'
    assert sha(root/'index.json')==DIGEST and sha(cache/'index.json')==SURFACES
    idx=json.loads((root/'index.json').read_text())
    keys=json.loads((cache/'index.json').read_text())
    fk=json.loads((Path(ds.render_root)/'commands.json').read_text())
    assert keys['source']==DIGEST and ds.action_digest==idx['stat']==fk['stats']
    data={}
    for r in ds.episodes:
        name=r['task']+'__'+str(r['episode_index'])
        m=idx['all'][name]
        assert m['split']==r['split']==split and r['raw_length']==m['length']
        assert m['cmd']==fk['actions'][name+'.npy']
        file=cache/(name+'.npz')
        assert sha(file)==keys['files'][name]
        with np.load(file,allow_pickle=False)as a:
            data[name]=(a['inv'],a['tf'])
    return data

class SurfaceData(Physics):
    def __init__(self,net,ds,device,split,meta=None):
        self.variant='physx_transport'
        self.split_head=meta['split_velocity_head'] if meta is not None else bool(int(os.environ['MW_SURFACE_HEAD']))
        assert ds.commands and split in ('train','test')
        if split=='test':assert all(meta[k]==v for k,v in self.signature().items())
        self.data=load_surfaces(ds,split)
        with torch.random.fork_rng(devices=[]):
            net.rigid=RigidBranch(net,self.split_head).to(device)

    def apply(self,net,keys,starts,guide,mask):
        net.vace.condition(guide,mask)
        clips=[]
        for key,start in zip(keys,starts,strict=True):
            inv,tf=self.data[key]
            ids=(start+4*np.arange(guide.shape[2])).clip(max=len(inv)-1)
            clips.append((inv[ids],tf[ids]))
        a,b=[torch.as_tensor(np.stack(xs),device=guide.device,dtype=torch.float32) for xs in zip(*clips)]
        with torch.autocast('cuda',enabled=False):
            net.rigid.routes=geometry(a,b,mask)

    def signature(self):
        return dict(variant=self.variant,physx_version=VERSION,physx_digest=DIGEST,
                    physx_input='surface_transport_18',surface_digest=SURFACES,
                    split_velocity_head=self.split_head)

    def report(self,net):
        return torch.stack([net.rigid.appearance_mlp[-1].weight.detach().float().norm(),
                            net.vace.after[0].weight.detach().float().norm()])

class RigidBranch(nn.Module):
    def __init__(self,net,split_head):
        super().__init__()
        from copy import deepcopy
        d=net.vace.patch.out_features
        self.appearance_mlp=nn.Sequential(nn.Linear(d+64,128),nn.SiLU(),nn.Linear(128,d,bias=False))
        nn.init.zeros_(self.appearance_mlp[-1].weight)
        if split_head:
            # Independent foreground velocity decoder, initialized from the same
            # pretrained output head. No GT velocity, RGB or mask is supplied.
            self.foreground=deepcopy(net.final_layer)
        self.routes=None

    def window(self,offset,length):
        assert 0<=offset and offset+length<=self.routes[0].size(1)
        return tuple(q[:,offset:offset+length] for q in self.routes)

    def appearance(self,transported,routes):
        # Project the physically transported visual values alongside 16 surface
        # samples per token. New surfaces can use shape even with no correspondence.
        alpha,shape=(x.flatten(1,2) for x in routes[4:])
        x=torch.cat([transported,shape.to(transported.dtype)],-1)
        return self.appearance_mlp(x)*alpha.to(transported.dtype)

    def finish(self,x,emb,head,features,routes):
        base=head(x,emb)
        if not hasattr(self,'foreground'):
            return base
        alpha=routes[4].flatten(1,2).to(base.dtype)
        fg=self.foreground(x+features,emb)
        # Mix predicted velocities, never post-processed RGB.
        return base+(fg-base)*alpha


