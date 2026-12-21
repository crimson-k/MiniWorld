"""Command-only PointWorld motion control at MiniWorld block 18 (index 17).

For a whole rollout the independent models see one RGB observation and
commanded FK. Training windows are sliced on RGB coordinates. No trajectory
label, object ID, real joint pose or generated video is a condition. Frame
offsets in KV inference are absolute, not the RoPE position in the cache.
"""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION='small_droid_paired_aloha_l18_20261221_v1'
DIGEST='03b3ff2481542e060daea840993b1db1d9521803a4e48065a21ddb7fd1e9a251'
MANIFOLD_DIM=32
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return r['task']+'__'+str(r['episode_index'])

def coordinates(z,mode):
    # Translation (m) and the first two columns of R-I for each command.
    # The diagnostic FK-only variant removes all scene-flow inputs.
    active=mode!='fk'
    pred=z['pair'] if active else z['fk']
    s=z['sigma'] if active else np.zeros(len(pred),dtype=np.float32)
    delta=pred[:,:3];pos=z['centre']+delta
    uv=(pos[:,:2]/pos[:,2:].clip(.15)*358.64218+np.array([160,120]))/16
    start=np.broadcast_to(uv[:1],uv.shape)
    rad=1.12*np.std(z['samples'][:,:2],axis=0)*358.64218/16/pos[:,2:].clip(.25)
    radius=np.clip(rad,.82,2.75)
    prev=np.maximum(np.arange(len(pos))-4,0)
    gate=1-np.exp(-12*z['gate'])
    quality=1/(1+(s/.0075)**4)
    raw=z['raw'] if active else np.zeros_like(delta)
    change=z['pw'][:,:3]-z['fk'][:,:3] if active else np.zeros_like(delta)
    hold=z['support'] if active else np.zeros((len(gate),2))
    # 0:8 current/last/initial pixel location & width in patch units.
    # 8 confidence, 9 approach, 10 depth, 11:17 offset & velocity,
    # 17:23 rotation, 23:29 PW displacement & disagreement,
    # 29:33 contact, holding, spread and predicted first contact.
    f=np.c_[gate,(pos[:,2]-.65)*6,delta*8,(delta-delta[prev])*50,
        pred[:,3:]*2,raw*gate[:,None]*25,change*70,hold,s*120,z['onset']]
    a=np.c_[uv,uv[prev],start,radius,quality,np.clip(f,-4,4)].astype('f')
    assert a.shape==(len(pos),33) and np.isfinite(a).all()
    return a

class Forecast:
    def __init__(self,root,ds,split,mode='paired'):
        root=Path(root)
        assert mode in ('paired','fk','off')
        assert ds.commands and split in ('train','test')
        file=root/'index.json'
        if sha(file)!=DIGEST:raise ValueError('Forecast version mismatch')
        index=json.loads(file.read_text())
        source=Path(ds.render_root)
        fk=json.loads((source/'commands.json').read_text())
        assert fk['stats']==ds.action_digest
        self.arrays={}
        for r in ds.episodes:
            name=key(r)
            assert r['split']==split and name not in self.arrays
            length,digest,cmd,rgb=index['all'][name]
            assert r['raw_length']==length and cmd==fk['actions'][name+'.npy']
            file=root/(name+'.npz')
            if sha(file)!=digest:raise ValueError('Forecast digest mismatch: '+name)
            with np.load(file,allow_pickle=False)as z:
                assert str(z['cmd'])==cmd and str(z['frame0'])==rgb and str(z['model_id'])==index['sha']
                a=coordinates(z,mode)
            assert len(a)==length
            self.arrays[name]=a
    def select(self,names,starts,count,device):
        # First latent is exactly the first sampled frame. Other latents use
        # the endpoint of each four-frame VAE group. Hold the last command
        # when the dataset pads a short crop.
        out=[]
        for k,first in zip(names,starts,strict=True):
            x=self.arrays[k];t=first+4*np.arange(count)
            assert 0<=first<max(1,len(x))
            out.append(x[t.clip(max=len(x)-1)])
        return torch.as_tensor(np.stack(out),device=device)

class MotionCondition(nn.Module):
    def __init__(self,d,basis=None):
        super().__init__()
        assert d==1152
        self.register_buffer('directions',torch.zeros(d,32) if basis is None else basis.contiguous().float())
        v,u=torch.meshgrid(torch.arange(15)+.5,torch.arange(20)+.5,indexing='ij')
        self.register_buffer('grid',torch.stack((u,v),-1).reshape(1,1,300,2),persistent=False)
        # Each output is a coefficient of one of the 32 tested directions.
        # Nothing can be added through this path outside their span.
        self.inputs=nn.Linear(32,96)
        self.state=nn.Linear(32,96,bias=False)
        self.norm=nn.LayerNorm(96)
        self.proj=nn.Linear(96,32,bias=False)
        nn.init.zeros_(self.proj.weight)
        self.mode='paired'
        self.pending=None
    def condition(self,v,mask):
        b,t,c=v.shape
        assert c==33 and mask.shape==(b,1,4*t-3,240,320)
        # [B,T,300,2], aligned with the 15x20 DiT grid.
        with torch.autocast('cuda',enabled=False):
            now,prev,origin,radius=v[:,:,:8].float().reshape(b,t,1,4,2).unbind(-2)
            q=v[:,:,None,8:9].float()
            p=v[:,:,None,9:10].float()
            rel=(self.grid-now)/radius
            gauss=lambda dist:torch.exp(-.5*dist.square().sum(-1,keepdim=True))
            fresh=gauss(rel)
            old=gauss((self.grid-prev)/radius)
            fixed=gauss((self.grid-origin)/radius)
            alpha=F.avg_pool2d(mask[:,0,::4].float().flatten(0,1)[:,None],16,16).reshape(b,t,300,1)
            # Preserve the wrist. Disagreement and near-complete occlusion
            # continuously reduce the residual, without changing the action.
            w=torch.maximum(torch.maximum(fresh,old),fixed*.55)
            w=w*q*(.35+.65*p)*(1-alpha).square()
            spatial=torch.cat([rel.clamp(-3,3),((self.grid-prev)/radius).clamp(-3,3),fresh,old,fixed,alpha],-1)
            desc=v[:,:,None,9:].expand(-1,-1,300,-1)
            feat=torch.cat((desc,spatial),-1)
        self.pending=(self.inputs(feat),w)
    def inject(self,x,offset):
        if self.mode=='off':return x
        h,w=self.pending
        b,n,d=x.shape
        assert n%300==0
        t=n//300
        assert 0<=offset and offset+t<=h.shape[1]
        cond=h[:,offset:offset+t].reshape(b,n,96)
        weight=w[:,offset:offset+t].reshape(b,n,1)
        u=self.directions.to(x.dtype)
        glimpse=F.layer_norm((x@u).float(),(32,))
        feat=F.silu(self.norm(cond+self.state(glimpse)))
        coeff=self.proj(feat)
        correction=(24*torch.tanh(coeff.float()*.5)*weight).to(x.dtype)@u.T
        return x+correction.to(x.dtype)

def attach(net,device,from_fit=None,mode='paired'):
    assert len(net.blocks)==28 and net.vace.patch.out_features==1152
    basis=None
    if from_fit is not None:
        w=torch.load(from_fit,map_location='cpu',weights_only=True)
        allowed={key(json.loads(v))for v in (Path(os.environ['ex'])/'fit.jsonl').read_text().splitlines()}
        assert len(w['keys'])==12 and set(w['keys'])<=allowed
        basis=w['weights'][18,0][:,:32].float()
        torch.testing.assert_close(basis.T@basis,torch.eye(32),atol=1e-5,rtol=1e-5)
    # Do not disturb the evaluation noise sequence.
    with torch.random.fork_rng(devices=[]):
        net.motion18=MotionCondition(1152,basis).to(device)
        net.motion18.mode=mode

class TrainMotion:
    def __init__(self,model,ds,device):
        self.source=Forecast(Path(os.environ['pwdata'])/'trajectories',ds,'train')
        self.file=Path(os.environ['cause'])/'mediator12.pt'
        attach(model.net,device,self.file)
    def signature(self):
        return dict(variant='pointworld18',pointworld_version=VERSION,
                    pointworld_data=DIGEST,projection_sha=sha(self.file),motion_block=18)
    def train_context(self,net,batch,frames,guide,mask):
        net.vace.condition(guide,mask)
        paths=[Path(w[0])for w in batch['windows']]
        keys=[f.parent.name.rsplit('_',1)[0]for f in paths]
        starts=[int(f.stem)for f in paths]
        fields=self.source.select(keys,starts,guide.shape[2],frames.device)
        net.motion18.condition(fields,mask)
    def report(self,net):
        return torch.stack([net.motion18.proj.weight.detach().float().norm(),
                         net.vace.after[0].weight.detach().float().norm()])

