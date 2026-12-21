"""Opt-in two-pass silhouette guidance. No simulation pose or future images."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from miniworld.vae.wan22_vae import unpatchify


class AssetGuide:
    def __init__(self, vae, seed, robot_mask, path, weight):
        self.vae,self.seed,self.strength=vae,seed,float(weight)
        self.adaptive=Path(path).parent.name=='adaptive'
        with np.load(path) as a:
            if self.adaptive:
                conf=torch.from_numpy(a['confidence']).to(seed.device).float()
                self.conf=conf[1:].reshape(-1,4).mean(1)
                self.asset=int(Path(path).stem)
                assert self.conf.max()>0
            shape=torch.from_numpy(a['mask']).to(seed.device).float()[:,None]
        self.N=len(shape)
        assert self.N==1+(robot_mask.shape[2]-1)//4*4
        arm=robot_mask[0,:,:self.N].transpose(0,1).float()
        maxpool=lambda v,k:F.max_pool2d(v,k,1,k//2)
        # Only guide the exterior contour of these two dark assets.
        band=(maxpool(shape,13)+maxpool(-shape,13)).clamp(0,1)
        self.weight=band*(1-maxpool(arm,9))
        contrast={920143:1.56,920245:1.24,920099:.84,920043:1.,920192:1.42,920297:1.04}
        self.target=1-(contrast[self.asset] if self.adaptive else 1.56)*shape
        self.local=F.max_pool2d(self.weight,16,16)*(1-F.avg_pool2d(arm,16,16))
        self.usable=[bool(x) for x in (self.weight.sum((1,2,3))>0).tolist()]
        self.last=-1
        self.calls=self.corrections=0
        self.ratios=[]
        self.mem=None

    def decode(self,z,start,state):
        vae=self.vae
        model=vae.model
        z=z/vae.scale[1].view(1,-1,1,1,1)+vae.scale[0].view(1,-1,1,1,1)
        outs=[]
        with torch.autocast('cuda',dtype=vae.dtype):
            for i in range(z.shape[2]):
                item=model.conv2(z[:,:,i:i+1])
                out=model.decoder(item,feat_cache=state,feat_idx=[0],first_chunk=(start+i==0))
                outs.append(unpatchify(out,patch_size=2))
        return torch.cat(outs,2)

    def begin_window(self):
        # Private VAE state from completed chunks. Never advance the live decoder.
        self.mem=list(self.vae.model._feat_map)
        self.last=self.vae.model._stream_frame_idx
        if not self.last:
            self.decode(self.seed,0,self.mem)
            self.last=1

    def __call__(self,current,updated,velocity,sigma,latent_start):
        if self.mem is None:self.begin_window()
        assert latent_start==self.last,(latent_start,self.last)
        length=current.shape[2]
        i=1+4*(latent_start-1)
        j=i+length*4
        assert j<=self.N
        clean=current.float()+sigma.float()*velocity.float()
        self.last+=length
        self.calls+=1
        if not any(self.usable[i:j]):
            self.decode(clean,latent_start,self.mem)
            return updated
        with torch.enable_grad():
            z=clean.detach().requires_grad_(True)
            y=self.decode(z,latent_start,self.mem)
            self.mem=[x.detach() if torch.is_tensor(x) else x for x in self.mem]
            with torch.autocast('cuda',enabled=False):
                g=y[0].float().mean(0)[:,None]
                def edge(v):
                    return torch.cat((v[:,:,1:-1,2:]-v[:,:,1:-1,:-2],v[:,:,2:,1:-1]-v[:,:,:-2,1:-1]),dim=1)
                w=self.weight[i:j,:,1:-1,1:-1]
                residual=g-self.target[i:j]
                loss=sum((edge(F.avg_pool2d(residual,k,1,k//2)).square()*w).sum() for k in (3,7))
                grad,=torch.autograd.grad(loss,z)
        spatial=self.local[i:j].reshape(length,4,*self.local.shape[1:]).amax(1).transpose(0,1)[None]
        grad=grad*spatial
        axes=(1,3,4)
        delta=(updated.float()-current.float())*spatial
        norm=lambda v:v.square().sum(axes,keepdim=True).sqrt()
        cap=self.strength
        if self.adaptive:
            # Integer contour fitting itself jitters. Don't boost tiny gradients.
            e=edge(F.avg_pool2d(residual.detach(),3,1,1)).square()*w
            measured=(e.reshape(length,4,-1).sum((1,2))/(2*w.reshape(length,4,-1).sum((1,2)).clamp_min(1))).sqrt()
            damp=((measured-.12)/.23).clamp(0,1)
            cap=cap*(damp*self.conf[latent_start-1:latent_start-1+length])[None,None,:,None,None]
        corr=grad*(cap*norm(delta)/norm(grad).clamp_min(1e-8))
        self.ratios.append((norm(corr)/norm(delta).clamp_min(1e-8)).flatten())
        self.corrections+=1
        return (updated.float()-corr).to(updated.dtype)

    def report(self):
        values=torch.cat(self.ratios)
        assert values.isfinite().all()
        print('[Asset] calls',self.calls,'corrected',self.corrections,'active latents',int((values>0).sum()),'median local ratio',float(values[values>0].median()),'max ratio',float(values.max()),flush=True)

