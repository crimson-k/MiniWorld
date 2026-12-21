"""Group D: a causal render input and a separate training-only structure teacher."""
from pathlib import Path
import json
import torch
from torch import nn
import torch.nn.functional as F

VERSION="fk14_surface_rgb6_v1"

def register_inputs(dataset, path, split, parents=None):
    path=Path(path)
    spec=json.loads((path/(split+'.json')).read_text())
    assert spec['version']==VERSION and spec['stats']==dataset.action_digest
    if parents is not None and spec['parents']!=parents:
        raise ValueError('Object predictors differ from the training setup')
    for row in dataset.episodes:
        name=row['task']+'__'+str(row['episode_index'])+'.npy'
        n,action,source=spec['rows'][name]
        if (row['raw_length'],row['video'],row['split'])!=(n,source,split):
            raise ValueError(name)
    dataset.surface_dir=path
    dataset.surface_spec=spec
    return spec['parents']

def attach_surface(net):
    # B,F,120,160,6 -> B,T,15,20,96 -> B,T,300,1152.
    # The original VACE readouts are zero initialized. Do not zero both stages.
    net.vace.surface_encoder=nn.Sequential(
        nn.Conv3d(6,96,(4,8,8),stride=(4,8,8),bias=False),nn.SiLU(),
        nn.Conv3d(96,net.vace.patch.out_features,1,bias=False)
    ).to(net.vace.patch.weight.device)

def inject(vace, maps):
    x=maps.permute(0,4,1,2,3).float()/255.
    cond=vace.surface_encoder(F.pad(x,(0,0,0,0,3,0))).flatten(3).permute(0,2,3,1)
    assert cond.shape==vace.context.shape
    vace.context=vace.context+cond

def training_teacher():
    from scripts.dreamtrue.object_fidelity.patch_feature_teacher import make_teacher
    return make_teacher()

def patch_features(net, im):
    z=net.prepare_tokens_with_masks((im-im.new_tensor([.485,.456,.406])[None,:,None,None])/.225)
    features=[]
    for i,block in enumerate(net.blocks):
        z=block(z)
        if i in (2,5,8,10):
            features.append(F.normalize(net.norm(z[:,1:]).float(),dim=-1))
        if i==10:break
    return torch.stack(features)

def surface_loss(vae, teacher, pred, clean, support, targets):
    # One randomly selected visible group per window. Anchor the decode with
    # the preceding three latent samples (limited VAE history, not a full rollout).
    b,c,t,_,_=pred.shape
    idx=torch.arange(b,device=pred.device)
    valid=(support[:,:,3]>0)&~clean.bool().reshape(b,t)
    valid[:,:3]=False
    which=torch.rand((b,t),device=pred.device).masked_fill(~valid,-1).argmax(1).clamp_min(3)
    keep=valid.any(1).float()
    seq=which[:,None]+torch.arange(-3,1,device=pred.device)
    z=pred.transpose(1,2)[idx[:,None],seq].transpose(1,2)
    # Decoder has its own device and stateless, local caches; VJP reaches
    # the four denoised latents and via them the same DiT that receives flow.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        current=vae.model.decode(z,vae.scale)[:,:,-1].float().clamp(-1,1)
    gt=targets[idx,which].permute(0,3,1,2).float()/127.5-1.
    x,y,s,_=support[idx,which].unbind(-1)
    s=s.clamp(16.,34.)
    axis=(torch.arange(196,device=x.device)-97.5)/196.
    px=x[:,None]+s[:,None]*5*axis
    py=y[:,None]+s[:,None]*5*axis
    grid=torch.stack(torch.broadcast_tensors((px[:,None]+.5)/160.-1,(py[:,:,None]+.5)/120.-1),-1)
    def crop(src):
        return .5+.5*F.grid_sample(src,grid,padding_mode='border',align_corners=False)
    pred_rgb=crop(current)
    ref=crop(gt)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        with torch.no_grad(): target=patch_features(teacher,ref)
        actual=patch_features(teacher,pred_rgb)
    # Spatial Gram on 196 normalized features. Central patches carry more weight.
    axis=axis.reshape(14,14).mean(1)
    w=(.25+torch.exp(-12.5*(axis[:,None].square()+axis.square()))).flatten()
    weights=(w[:,None]*w[None]).sqrt()
    err=actual@actual.transpose(-2,-1)-target@target.transpose(-2,-1)
    gram=((err.square()+.00025).sqrt()-.00025**.5).mul(weights).sum((-1,-2))/weights.sum()
    feat=((actual-target).square().sum(-1)*w).sum(-1)/w.sum()
    pixel=(pred_rgb-ref).abs().mean((1,2,3))
    def reduce(q):return (q*keep).sum()/keep.sum().clamp_min(1.)
    vals=torch.stack([reduce(gram.mean(0)),reduce(feat.mean(0)),reduce(pixel)])
    return vals@vals.new_tensor([6.5,1.45,1.]),torch.cat([vals.detach(),keep.sum()[None]])

