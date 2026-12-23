"""DreamTrue Stage I action conditions for MiniWorld's single fixed head camera.

RGB stores left/right gripper openings on background R/G. The fourth byte
encodes normalized depth with zero reserved for the amodal mask background.
Camera rays are constant for this rig; no GT joint or future observation input.
"""
from copy import deepcopy
import math
import torch
from torch import nn
import torch.nn.functional as F


RENDER_CONDITION = "aloha_fk14_head_render_only_v3"


def render_timeline(latents, frames):
    # Streaming slices this axis for its KV cache. There are no action features.
    b, _, t, _, _ = latents.shape
    if frames.shape[:2] != (b, 4*t-3):
        raise ValueError("Stage I requires one render per RGB frame (4*T-3)")
    return latents.new_empty(b, t, 0)


def plucker():
    v, u = torch.meshgrid(torch.arange(240)+.5, torch.arange(320)+.5, indexing="ij")
    cam = torch.stack(((u-160)/358.64218,(v-120)/358.64218,torch.ones_like(u)),dim=-1)
    R = torch.tensor([[1.,0.,0.],[0.,-.8,-.6],[0.,.6,-.8]])
    directions = F.normalize(cam @ R, dim=-1)
    origins = torch.tensor([-.032,-.45,1.35]).expand_as(directions)
    return torch.cat((directions,torch.linalg.cross(origins,directions)),dim=-1).permute(2,0,1)[None,:,None]


@torch.no_grad()
def encode_render(vae, frames, chunk_frames=8):
    from miniworld.vae.codec import vae_encode
    # [B,4T-3,240,320,4] -> two separate [B,48,T,15,20] VAE results.
    video=frames.permute(0,4,1,2,3)
    def encode(tensor):
        v=tensor.to(torch.float32).contiguous(memory_format=torch.channels_last_3d)
        return vae_encode(vae,v.mul_(2./255.).sub_(1.),chunk_frames=chunk_frames)
    rgb=encode(video[:,:3])
    depth=encode(video[:,3:].expand(-1,3,-1,-1,-1))
    return torch.cat((rgb,depth),dim=1),video[:,3:]>0


class LoRA(nn.Module):
    """Separate rank-128 updates for Q/K/V, O and both fused FFN projections."""
    def __init__(self, layer, parts=1, rank=128):
        super().__init__()
        self.base=layer
        self.parts=parts
        self.a=nn.Linear(layer.in_features,rank*parts,bias=False)
        self.b=nn.Parameter(torch.zeros(parts,rank,layer.out_features//parts))

    def forward(self,x):
        base=self.base(x)
        low=self.a(x).reshape(-1,self.parts,self.b.shape[1]).transpose(0,1)
        return base+torch.bmm(low,self.b).transpose(0,1).reshape_as(base)


def add_lora(block):
    block.attn.qkv=LoRA(block.attn.qkv,3)
    block.attn.proj=LoRA(block.attn.proj)
    block.mlp.w12=LoRA(block.mlp.w12)
    block.mlp.w3=LoRA(block.mlp.w3)


class VisualAction(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.layers=tuple(range(0,net.depth,5))
        dim=net.x_embedder.proj.out_channels
        self.blocks=nn.ModuleList(deepcopy(net.blocks[i]) for i in self.layers)
        self.register_buffer("rays",plucker(),persistent=False)
        self.mask_cam=nn.Conv3d(7,64,(4,8,8),stride=(4,8,8))
        self.norm=nn.GroupNorm(8,64)
        # Spatial 2x2 packing matches Wan2.2's 16x spatial VAE compression.
        self.patch=nn.Linear(96+64*4,dim)
        self.before=nn.Linear(dim,dim)
        self.after=nn.ModuleList(nn.Linear(dim,dim) for _ in self.layers)
        for p in self.after:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)
        self.context=None

    def condition(self,rgbd,mask,object_mask=None):
        b,_,t,h,w=rgbd.shape
        assert mask.shape==(b,1,4*t-3,240,320) and (h,w)==(15,20)
        # Exact factorization of Conv3d([mask, rays]) for a static camera.
        # The first group has three zero frames on the left, subsequent groups
        # have four real frames. Avoid a [B,7,125,240,320] materialization.
        k=self.mask_cam.weight
        stride=self.mask_cam.stride
        mask_out=F.conv3d(F.pad(mask.to(rgbd.dtype),(0,0,0,0,3,0)),k[:,:1],self.mask_cam.bias,stride)
        if hasattr(self,"object_mask"):
            assert object_mask is not None and object_mask.shape==mask.shape
            obj=F.pad(object_mask.to(rgbd.dtype),(0,0,0,0,3,0))
            mask_out=mask_out+self.object_mask(obj)
        else:
            assert object_mask is None
        rays=F.pad(self.rays.expand(1,-1,5,-1,-1),(0,0,0,0,3,0))
        cam=F.conv3d(rays,k[:,1:],None,stride)
        cam=torch.cat((cam[:,:,:1],cam[:,:,1:].expand(-1,-1,t-1,-1,-1)),2)
        # Normalize each 4-frame group independently, without later actions.
        grouped=(mask_out+cam).transpose(1,2).flatten(0,1)
        geom=F.silu(self.norm(grouped)).unflatten(0,(b,t)).transpose(1,2)
        geom=geom.reshape(b,64,t,h,2,w,2).permute(0,2,3,5,1,4,6).reshape(b,t,h,w,-1)
        ctx=torch.cat((rgbd.permute(0,2,3,4,1),geom),-1)
        self.context=self.before(self.patch(ctx)).reshape(b,t,h*w,-1)

    def initial(self,x,offset):
        if self.context is None:
            raise RuntimeError("Missing action-only render input")
        length=x.shape[1]//self.context.shape[2]
        context=self.context[:,offset:offset+length]
        if hasattr(self,'atlas'):
            context=self.atlas.inject(context,offset)
        return x+context.flatten(1,2)


def attach(net,mode):
    if mode not in ('full','lora'):
        raise ValueError(mode)
    device=net.x_embedder.proj.weight.device
    # Keep the 3000-step base parameter layout for strict checkpoint and Muon
    # restoration. Neither the action MLP nor its learned null token is executed.
    net.action_encoder.requires_grad_(False)
    net.null_action.requires_grad_(False)
    net.vace=VisualAction(net)
    if mode=='lora':
        net.requires_grad_(False)
        for block in [*net.blocks,*net.vace.blocks]:
            add_lora(block)
        for m in (net.vace.mask_cam,net.vace.norm,net.vace.patch,net.vace.before,net.vace.after):
            m.requires_grad_(True)
    net.to(device)
    net.cache_depth=net.depth+len(net.vace.layers)


def extend_optimizer(optimizer,branch,lr):
    # Preserve all base Muon momentum and Adam statistics, add only new params.
    from miniworld.muon import MuonWithAuxAdam,get_muon_param_groups
    extra=MuonWithAuxAdam(get_muon_param_groups(branch,weight_decay=0.,lr=lr))
    for group in extra.param_groups:
        optimizer.add_param_group(group)
