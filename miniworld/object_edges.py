"""Training only: visible-subject image gradients on the main clean estimate."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from miniworld.vae.wan22_vae import unpatchify


def target_support(path, ids, start):
    # Project the same object slot as the independent appearance reconstruction.
    with np.load(path) as a:
        xyz = a["object_pose"][ids, 0, :3]
        px = a["object_pixels"][ids, 0].astype(np.float32)
        E = a["E"]
        p = (xyz @ E[:, :3].T + E[:, 3]) @ a["K"].T
        uv = p[:, :2] / np.maximum(p[:, 2:], 1e-6)
        ok = (px >= a["object_pixels"][0, 0] * .25) & (px > 0) & (p[:, 2] > 0)
        ok &= ((uv >= 0) & (uv < [320, 240])).all(axis=1)
        ok &= ids == start + np.arange(len(ids))
        sigma = np.maximum(16., np.sqrt(px / np.pi))
        return torch.from_numpy(np.column_stack((uv, sigma, ok)).astype(np.float32))


def decode_training(vae, latent):
    # Same causal decoder as the sampler, with explicit state for recomputation.
    # Do not call the no_grad video preview or mutate the live VAE stream.
    model = vae.model
    cache = (None,) * model._conv_num
    def decode_one(z, state, first):
        features = list(state)
        x = model.conv2(z)
        y = model.decoder(x, feat_cache=features, feat_idx=[0], first_chunk=first)
        return unpatchify(y, patch_size=2), tuple(features)
    z = latent / vae.scale[1].view(1,-1,1,1,1) + vae.scale[0].view(1,-1,1,1,1)
    def segment(part, state, first):
        frames = []
        for j, item in enumerate(part.split(1, dim=2)):
            image, state = checkpoint(decode_one, item, state, first and j==0,
                                      use_reentrant=False, preserve_rng_state=False)
            frames.append(image)
        return torch.cat(frames, dim=2), state
    frames = []
    with torch.autocast('cuda', dtype=vae.dtype):
        for i, part in enumerate(z.split(6,dim=2)):
            image, cache = checkpoint(segment,part,cache,i==0,use_reentrant=False,preserve_rng_state=False)
            frames.append(image)
    return torch.cat(frames,dim=2).float().clamp(-1,1)


def align_edges(image, rgb, support, clean, arm):
    """Translation only, integer search within 16 px; offsets never enter the model."""
    b, c, t, h, w = image.shape
    x,y,radius,visible = support.float().reshape(-1,4).unbind(-1)
    idx = (torch.arange(t,device=image.device)+3)//4
    valid = visible*(1-clean[:,idx].flatten().float())
    d = torch.arange(-48,48,device=image.device)
    xx = x.round().long()[:,None,None]+d[None,None,:]
    yy = y.round().long()[:,None,None]+d[None,:,None]
    ids=(yy.clamp(0,h-1)*w + xx.clamp(0,w-1)).flatten(1)
    def crop(v):
        flat=v.transpose(1,2).reshape(b*t,v.shape[1],h*w)
        return flat.gather(2,ids[:,None].expand(-1,v.shape[1],-1)).reshape(b*t,v.shape[1],96,96).float()
    kernel = image.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
    k=torch.stack((kernel,kernel.T))[:,None]
    def sobel(v):
        return F.conv2d(crop(v).reshape(-1,1,96,96),k,padding=1).reshape(b*t,c*2,96,96)
    gt, pred = sobel(rgb), sobel(image)
    with torch.no_grad():
        # Exclude rendered arm and out-of-image boundaries from the target.
        in_bounds = (xx>0)&(xx<w-1)&(yy>0)&(yy<h-1)
        keep = in_bounds & (F.max_pool2d(crop(arm),3,1,1)[:,0]==0)
        dist = d.float().square()
        weights = torch.exp(-.5*(dist[:,None]+dist[None,:])/radius[:,None,None].square())
        weights *= keep & (d.abs()[:,None]<31) & (d.abs()[None,:]<31)
        # Correlate signed gradients in the 96px patch. Zero template margin
        # prevents the FFT's circular wraparound in the 33x33 search.
        def corr(a,b):
            return torch.fft.irfft2((torch.fft.rfft2(a).conj()*torch.fft.rfft2(b)).sum(1))
        dot=corr(gt*weights[:,None],pred)
        norm=corr(weights[:,None],pred.square().sum(1,keepdim=True))
        gt_norm=(gt.square()*weights[:,None]).sum((1,2,3))
        score=dot/(norm.clamp_min(1e-8)*gt_norm[:,None,None].clamp_min(1e-8)).sqrt()
        shift=d[32:65]
        candidates=score[:,shift[:,None],shift[None,:]].flatten(1)
        best=candidates.argmax(1)
        dy,dx=best//33-16,best%33-16
        # Ignore flat / unobservable regions. Do not substitute background matches.
        valid *= (gt_norm>1e-7)&(candidates.amax(1)>0)
        rr=d[18:79]
        indices=(rr[None,:,None]+48+dy[:,None,None])*96+rr[None,None,:]+48+dx[:,None,None]
        weight=weights[:,18:79,18:79]
        weight=weight/weight.sum((-2,-1),keepdim=True).clamp_min(1.e-8)
    aligned=pred.flatten(2).gather(2,indices.flatten(1)[:,None].expand(-1,2*c,-1)).view(-1,2*c,61,61)
    difference=(aligned-gt[:,:,18:79,18:79]).abs().mean(1)
    per_frame=(difference*weight).sum((-2,-1))
    return (per_frame*valid).sum()/valid.sum().clamp_min(1),valid.sum(),((dx.abs()==16)|(dy.abs()==16)).float().mul(valid).sum()


def edge_loss(vae,pred,rgb,support,clean,arm):
    # Exact VJP through the frozen decoder. Free decoder activations before
    # DiT backward; the surrogate has the original loss value and derivative.
    total=count=hits=0.
    for i in range(pred.size(0)):
        z=pred[i:i+1]
        leaf=z.detach().requires_grad_()
        image=decode_training(vae,leaf)
        assert image.shape==rgb[i:i+1].shape
        value,used,border=align_edges(image,rgb[i:i+1],support[i:i+1],clean[i:i+1],arm[i:i+1])
        grad,=torch.autograd.grad(value,leaf)
        total=total+(value.detach()+((z-z.detach())*grad).sum())*used
        count=count+used
        hits=hits+border
        del image,leaf,value
    return total/count.clamp_min(1),count,hits


class EdgeProbe:
    """Compare gradients of two losses on the same trunk and full global batch."""
    def __init__(self, net):
        self.params = [p for k,p in net.named_parameters()
                       if p.requires_grad and not k.startswith(("vace.","object_memory."))]
        self.sums = [[None]*len(self.params) for _ in range(2)]

    def add(self, flow, shape, accumulation):
        for loss, dst in zip((flow,shape), self.sums):
            grad = torch.autograd.grad(loss/accumulation, self.params,
                                       retain_graph=True, allow_unused=True)
            for i,g in enumerate(grad):
                if g is not None:
                    if dst[i] is None:
                        dst[i] = g.detach().float()
                    else:
                        dst[i].add_(g)

    def finish(self):
        shared = [(f,s) for f,s in zip(*self.sums) if f is not None and s is not None]
        def dot(i,j):
            return torch.stack([(p[i]*p[j]).sum() for p in shared]).sum().item()
        f, s = math.sqrt(dot(0,0)), math.sqrt(dot(1,1))
        assert math.isfinite(f+s) and min(f,s)>0
        coef = .10*f/s
        print(f"[EdgeProbe] shared={len(shared)} flow={f:.9g} edge={s:.9g} "
              f"cosine={dot(0,1)/(f*s):.7g} lambda={coef:.12g}",flush=True)
        return coef

