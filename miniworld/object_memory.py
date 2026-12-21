"""First-image and causal appearance memory for head-camera MiniWorld. No trajectory predictor."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

VERSION = "first16_dynamic16_causal_tm2i_v2"


def reconstruction_target(path):
    # Training only. Pick a different image with a visible subject. No label
    # enters the memory encoder, the action conditioning or the sampler.
    with np.load(path) as a:
        pixels = a["object_pixels"][:, 0]
        xyz = a["object_pose"][:, 0, :3]
        E = a["E"]
        p = (xyz @ E[:, :3].T + E[:, 3]) @ a["K"].T
        uv = p[:, :2] / p[:, 2:]
        ok = (pixels >= pixels[0] * .25) & (p[:, 2] > 0)
        ok &= ((uv >= 0) & (uv < [320, 240])).all(axis=1)
        ok[0] = False
        choices = np.flatnonzero(ok)
        if not len(choices):
            raise ValueError(f"No visible non-reference image in {path}")
        i = int(choices[torch.randint(len(choices), ()).item()])
        # Approximate spatial support, not a segmentation mask. Latent stride 16.
        y, x = np.mgrid[:15, :20] + .5
        u, v = uv[i] / 16
        sigma = max(1., math.sqrt(float(pixels[i]) / math.pi) / 16)
        weight = np.exp(-((x-u)**2 + (y-v)**2) / (2*sigma**2))
        return i, torch.from_numpy((weight / weight.sum()).astype(np.float32))


class MemoryRead(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.kv = nn.Linear(width, 2*width)
        self.out = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, bank):
        # [B*T,300,D] queries read [B*T,32,128] anchor and dynamic tokens.
        q = self.query(x)
        k, v = self.kv(bank).chunk(2, -1)
        q, k, v = [a.unflatten(-1, (4, -1)).transpose(1, 2) for a in (q, k, v)]
        retrieved = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return x + self.out(retrieved)


class ObjectMemory(nn.Module):
    def __init__(self, net):
        super().__init__()
        dim = net.x_embedder.proj.out_channels
        width = 128
        self.input = nn.Linear(48, width)
        self.spatial = nn.Parameter(torch.randn(300, width) * .02)
        self.queries = nn.Parameter(torch.randn(16, width) * .02)
        self.extract = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readers = nn.ModuleDict({str(i): MemoryRead(dim, width) for i in net.vace.layers})
        # Same 16 slots across chunks. Each independently chooses how much of
        # its old appearance to retain after attending to the completed chunk.
        self.refresh = nn.MultiheadAttention(width, 4, batch_first=True)
        self.mix = nn.Linear(2*width, 1)
        self.dynamic_norm = nn.LayerNorm(width)
        self.probe_mode = None
        self.clear()

    def set_render_mask(self, mask):
        # Rendered commands only. Each latent covers its own four RGB ticks (first: one).
        x = F.pad(mask.float(), (0,0,0,0,3,0))
        self.nonarm = 1-F.max_pool3d(x,(4,16,16)).flatten(3).transpose(1,2).transpose(2,3)

    def clear(self):
        # Runtime state only. No trajectory features in state_dict or next video.
        self.bank = self.recon_bank = None
        self.snapshots = {}
        self.completed = 0

    def _seed(self, first):
        # [B,48,1,15,20] -> [B,16,128]. Never overwritten during a rollout.
        if first.shape[1:] != (48, 1, 15, 20):
            raise ValueError(first.shape)
        src = self.input(first.flatten(2).transpose(1, 2)) + self.spatial
        q = self.queries.expand(len(src), -1, -1)
        anchor = self.norm(q + self.extract(q, src, src, need_weights=False)[0])
        # Identical keys at t=0 give exactly the original first-image attention.
        return torch.cat((anchor, anchor), dim=1)

    def _advance(self, bank, chunk):
        # chunk [B,48,k,15,20] -> k*300 visual tokens. No other chunk enters.
        anchor, old = bank.chunk(2, dim=1)
        tokens = self.input(chunk.movedim(1, -1).flatten(2, 3)) + self.spatial
        tokens = tokens.flatten(1, 2)
        evidence = self.refresh(anchor + old, tokens, tokens, need_weights=False)[0]
        proposal = self.dynamic_norm(anchor + evidence)
        amount = self.mix(torch.cat((old, proposal), dim=-1)).sigmoid()
        dynamic = old + amount * (proposal - old)
        return torch.cat((anchor, dynamic), dim=1)

    def prepare_training(self, first, video, chunk_size, target_offset):
        # Teacher forcing within a random training window. Store the bank BEFORE
        # consuming each chunk. Latent i ends at RGB index 4*i (including i=0).
        self.clear()
        bank = self._seed(first)
        before = []
        recon = bank
        for start in range(0, video.shape[2], chunk_size):
            chunk = video[:, :, start:start+chunk_size]
            before.extend([bank] * chunk.shape[2])
            bank = self._advance(bank, chunk)
            last_rgb = 4 * (start + chunk.shape[2] - 1)
            # The still can precede the crop. Never reconstruct it from itself,
            # a group containing it, or a later group.
            recon = torch.where((target_offset > last_rgb)[:, None, None], bank, recon)
        self.bank = torch.stack(before, dim=1)  # [B,T,32,128]
        self.recon_bank = recon[:, None]

    def begin_stream(self, first):
        self.clear()
        self.snapshots[0] = self._seed(first)

    def finish_chunk(self, index, clean):
        if index != self.completed:
            raise ValueError("Only the next completed chunk can enter memory")
        bank = self.snapshots[index]
        self.snapshots[index+1] = bank if self.probe_mode in ("anchor","off") else self._advance(bank, clean)
        self.completed += 1

    def select_window(self, start, end, chunk_size):
        # start/end are absolute latent offsets, independent of sliding RoPE.
        # Completed chunks can still be in the window, or re-run for KV commit.
        # Give them their own pre-write state, never a newer snapshot.
        if self.probe_mode=="exclude_arm":
            self.keep = self.nonarm[:,start:end].reshape(len(self.nonarm),-1,1)
        self.bank = torch.stack([
            self.snapshots[min(i // chunk_size, self.completed)]
            for i in range(start, end)
        ], dim=1)
        for i in list(self.snapshots):
            if i < min(start // chunk_size, self.completed):
                del self.snapshots[i]

    def read(self, x, index, *, reconstruct=False):
        if self.probe_mode=="off":
            return x
        bank = self.recon_bank if reconstruct else self.bank
        if bank is None or x.shape[1] != bank.shape[1] * 300:
            raise ValueError("Object memory and video timeline differ")
        # Per-frame batch dimension prevents attention across memory timestamps.
        y = self.readers[str(index)](x.reshape(-1, 300, x.shape[-1]), bank.flatten(0, 1))
        y = y.reshape_as(x)
        if self.probe_mode=="exclude_arm":
            return torch.where(self.keep.bool(),y,x)
        return y


def attach_memory(net):
    net.object_memory = ObjectMemory(net).to(net.x_embedder.proj.weight.device)


def reconstruction_loss(denoiser, image, weight):
    # Separate one-frame call with shared DiT and memory, no control branch or
    # main-video KV. The independent target cannot condition video generation.
    noise = torch.randn_like(image)
    t = denoiser.shift_timestep(torch.rand(len(image), device=image.device), denoiser.timestep_shift)
    z = torch.lerp(image.float(), noise.float(), t[:, None, None, None, None])
    pred = denoiser.net.reconstruct_image(z.to(image.dtype), t)
    mse = (pred.float() - (image.float()-noise.float())).square().mean((1, 2))
    return (mse * weight.float()).sum((1, 2)).mean()


class GradientProbe:
    """Measure the two separate gradients of a full global batch before clipping."""
    def __init__(self, net):
        self.named = [(k, p) for k, p in net.named_parameters() if p.requires_grad and not k.startswith("vace.")]
        self.aux = [None] * len(self.named)

    def collect(self, loss):
        grads = torch.autograd.grad(loss, [p for _, p in self.named], allow_unused=True)
        for i, g in enumerate(grads):
            if g is not None:
                if self.aux[i] is None:
                    self.aux[i] = g.detach()
                else:
                    self.aux[i].add_(g.detach())

    @torch.no_grad()
    def combine(self):
        shared = [(p.grad, g) for (k, p), g in zip(self.named, self.aux)
                  if not k.startswith("object_memory.") and p.grad is not None and g is not None]
        def norm(gs):
            return torch.stack([torch.linalg.vector_norm(g.float()) for g in gs]).norm().item()
        flow, obj = norm(f for f, _ in shared), norm(a for _, a in shared)
        if not (math.isfinite(flow+obj) and min(flow, obj) > 0):
            raise ValueError((flow, obj))
        coefficient = .10 * flow / obj
        for (_, p), g in zip(self.named, self.aux):
            if g is not None:
                if p.grad is None:
                    p.grad = g.mul_(coefficient)
                else:
                    p.grad.add_(g, alpha=coefficient)
        print(f"[MemoryProbe] shared={len(shared)} flow_norm={flow:.9g} recon_norm={obj:.9g} lambda={coefficient:.12g}", flush=True)
        return coefficient

