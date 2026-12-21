"""Opt-in second-pass RGB or latent guidance from an earlier rollout, never GT video."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from miniworld.asset_guidance import AssetGuide
from miniworld.vae.codec import vae_encode

class AppearanceGuide(AssetGuide):
    def __init__(self, vae, seed, arm_mask, key, ref_dir, mode, strength, item):
        self.vae,self.seed=vae,seed
        self.mode,self.strength=mode,float(strength)
        if not 0 < self.strength <= 1:raise ValueError("Invalid appearance guidance cap")
        with np.load(Path(ref_dir)/(key+'.npz'),allow_pickle=False) as data:
            if (str(data['task']),int(data['episode']))!=(item['task'],int(item['source_episode_index'])):
                raise ValueError('Wrong first pass for this episode')
            src=Path(str(data['origin']))
            if mode=='transport':
                import os
                raw_path=Path(os.environ['scene'])/Path(ref_dir).parent.name/'raw'/(key+'.npz')
                with np.load(raw_path,allow_pickle=False) as content:
                    if (str(content['task']),int(content['episode']))!=(item['task'],int(item['source_episode_index'])):
                        raise ValueError("Expected matching first-pass codes")
                    original=torch.from_numpy(content['bgr']).to(seed.device).float().flip(-1).permute(0,3,1,2)/127.5-1.
                    native=torch.from_numpy(content['latent']).to(seed.device).float()
            if mode=='residual':
                original=torch.from_numpy(data['im']).to(seed.device).float().flip(-1).permute(0,3,1,2)/127.5-1.
            if src.name!=f"episode{item['source_episode_index']}.mp4" or src.parents[1].name!='pred' or src.parent.name!=item['task']:
                raise ValueError('References must be tied to a generated first pass')
            if mode=='paired':
                # Reuse a frozen target built from two appearance residuals. The RGB
                # before and after each restoration uses the same codec convention.
                # The conditioning frame is not guided; later latents use 4 RGB frames each.
                import hashlib
                if not (src.is_file() and str(data['source_sha'])==hashlib.sha256(src.read_bytes()).hexdigest()):
                    raise ValueError('Appearance reference and source video differ')
                if src.parents[4].name!=str(int(data['step']))+'step' or src.parents[3].name!='C':
                    raise ValueError('Expected matching C step and source')
                code=torch.from_numpy(data['code'])
                if code.dtype!=torch.float32 or not torch.isfinite(code).all():
                    raise ValueError('Invalid appearance latent')
                self.ztarget=code.to(seed.device)
                target=None
            else:
                target=torch.from_numpy(data['goal']).to(seed.device).float().flip(-1).permute(0,3,1,2)/127.5-1.
            masks=torch.from_numpy(data['masks']).to(seed.device).float().permute(0,3,1,2)/255.
            conf=torch.from_numpy(data['q']).to(seed.device).float()
        self.N=masks.shape[0] if mode=='paired' else target.shape[0]
        if mode=='paired':
            if tuple(self.ztarget.shape)!=(1,seed.shape[1],1+(self.N-1)//4,*seed.shape[-2:]):
                raise ValueError('The appearance latent does not match this clip')
        assert self.N==arm_mask.shape[2] and self.N%4==1
        assert masks.shape==(self.N,2,240,320) and conf.shape==(self.N,2)
        arm=arm_mask[0].transpose(0,1).float()
        # Image-derived silhouettes and a six-pixel neighborhood. The first-pass arm acts as an occluder.
        vis=masks[:,:1]
        bg=masks[:,1:2]
        local=F.max_pool2d(vis,13,1,6)
        weight=(.2*bg+.8*local)*(1-arm*(1-vis)*.8)
        confidence=((conf[:,0]-.37)/.50).clamp(0,1)*((conf[:,1]-.12)/.36).clamp(0,1)
        self.weight=weight*confidence[:,None,None,None]
        self.local=F.max_pool2d(self.weight,16,16)
        self.target=target
        self.usable=(self.weight.sum((1,2,3))>12).tolist()
        self.calls=self.corrections=0
        self.last=-1;self.ratios=[];self.mem=None
        if mode=='inverted':
            src=Path(ref_dir).parent/'codes_6'/(key+'.npy')
            self.ztarget=torch.from_numpy(np.load(src)).to(seed.device)
            assert self.ztarget.shape[2]==1+(self.N-1)//4
        if mode in ('latent','residual','balanced','projected','transport'):
            with torch.no_grad():
                self.ztarget=vae_encode(vae,target.permute(1,0,2,3)[None].contiguous(),chunk_frames=8)
            assert self.ztarget.shape[2]==1+(self.N-1)//4
            if mode in ('residual','transport'):
                with torch.no_grad():
                    self.zoriginal=vae_encode(vae,original.permute(1,0,2,3)[None].contiguous(),chunk_frames=8)
                self.offset=self.ztarget.float()-self.zoriginal.float()
                if mode=='transport':self.ztarget=native+.95*self.offset

    def __call__(self,current,updated,velocity,sigma,latent_start):
        n=current.shape[2];i=1+4*(latent_start-1);j=i+n*4
        assert 0<i<j<=self.N
        clean=current.float()+sigma.float()*velocity.float()
        self.calls+=1
        if self.mode=='rgb':
            if self.mem is None:self.begin_window()
            assert latent_start==self.last,(latent_start,self.last)
            self.last+=n
            if not any(self.usable[i:j]):
                self.decode(clean,latent_start,self.mem)
                return updated
            with torch.enable_grad():
                z=clean.detach().requires_grad_(True)
                y=self.decode(z,latent_start,self.mem)
                self.mem=[v.detach() if torch.is_tensor(v) else v for v in self.mem]
                with torch.autocast('cuda',enabled=False):
                    diff=y[0].float().transpose(0,1)-self.target[i:j]
                    w=self.weight[i:j]
                    # Color and high-frequency detail, measured in the visible region only.
                    hf=diff-F.avg_pool2d(diff,5,1,2,count_include_pad=False)
                    loss=((diff.square()+hf.square()*.70)*w).sum()
                    grad,=torch.autograd.grad(loss,z)
        else:
            grad=clean-self.ztarget[:,:,latent_start:latent_start+n].float()
        area=self.local[i:j].reshape(n,4,*self.local.shape[1:]).amax(1).transpose(0,1)[None]
        if self.mode=='residual':
            # Transport only the estimated appearance change, keeping the first-pass motion intact.
            grad=-self.offset[:,:,latent_start:latent_start+n]
            area=area*.60+.40
        if self.mode=='balanced':area=area*.55+.45
        if self.mode in ('projected','inverted','transport','paired'):
            # The total allowed correction is tied to the current update norm, with stronger
            # mixing on the predicted surface and a lower background allowance.
            area=.58*area+.42
        axes=(1,3,4)
        norm=lambda v:v.square().sum(axes,keepdim=True).sqrt()
        change=(updated.float()-current.float())*area
        grad=grad*area
        bound=self.strength*norm(change)
        gain={'latent':.24,'rgb':.028,'residual':.20,'balanced':.105,'projected':.44,'inverted':.44,'transport':.56,'paired':.56}[self.mode]
        delta=grad*torch.minimum(bound/norm(grad).clamp_min(1.e-7),torch.full_like(bound,gain))
        self.ratios.append((norm(delta)/norm(change).clamp_min(1.e-7)).flatten())
        self.corrections+=1
        return (updated.float()-delta).to(updated.dtype)
    def report(self):
        if not self.ratios:print('[Appearance] no visible surface',flush=True);return
        values=torch.cat(self.ratios)
        assert values.isfinite().all() and float(values.max())<=self.strength+.0005
        print('[Appearance]',self.mode,'calls',self.calls,'corrected',self.corrections,'ratio mean/max',round(float(values.mean()),5),round(float(values.max()),5),flush=True)

