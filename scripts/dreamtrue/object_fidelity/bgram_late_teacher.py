"""Frozen Bgram as an online target, evaluated only on the native low-noise training blocks."""
import torch,json,os
from pathlib import Path
import numpy as np
from miniworld.object_edges import EdgeProbe
from guide_bgram_round19 import Fusion,renderer_precision,qrgb
from rgb_io import key,length

def install(cls,current,folder):
    train={key(r):r for r in map(json.loads,(Path(os.environ['data'])/'metadata_train.jsonl').read_text().splitlines())}
    assert len(train)==480 and all(r['split']=='train' for r in train.values())
    old_t=cls._build_diffusion_forcing_timesteps
    def times(self,*args,**kwargs):
        ans=old_t(self,*args,**kwargs)
        self.batch_times=ans[0].detach()
        return ans
    cls._build_diffusion_forcing_timesteps=times
    main=cls.forward
    system=None
    calibration=folder/'teacher.json'
    coefficient=json.loads(calibration.read_text())['weight'] if calibration.exists() else None
    cache={}
    step=0
    @torch.no_grad()
    def correction(vae,window,pred,l):
        nonlocal system
        # Exact crop stored by the normal 125-frame B dataloader.
        path=Path(window[0]); row=train[path.parent.name.rsplit('_',1)[0]]
        start=int(path.stem)
        lo=4*l-3 if l else 1
        stop=4*(l+2)-3
        with torch.autocast('cuda',dtype=vae.dtype):
            prefix=qrgb(vae.model.decode(pred[:,:,:l+2].contiguous(),vae.scale))
        assert len(prefix)==stop
        # Include preceding observations for the temporal tracker, leave the anchor at frame zero.
        history=max(0,lo-8)
        s=slice(start+history,start+stop)
        assert s.stop<=length(row)
        with torch.random.fork_rng(devices=[0]),renderer_precision(),torch.inference_mode():
            if system is None:system=Fusion()
            # Only slice the two stateless rasterizers. Keep all command/servo histories.
            uid=key(row)
            if uid not in cache:
                controls=system.controls
                stop_at=lambda op:lambda data,unused:op(data,s)
                system.controls=(*controls[:3],stop_at(controls[3]),stop_at(controls[4]))
                system.setup(row)
                system.controls=controls
                im,m0,pose,tf,cmd,field=system.info
                cache[uid]=(im,m0,pose,tf,system.fixed,system.arm,system.ref,system.top,system.ref8,system.which)
            else:
                from sample_actor_view import batchval
                im,m0,pose,tf,_,_,system.ref,system.top,system.ref8,system.which=cache[uid]
                # Both rasterizers accept only the per-frame FK and opening.
                from transfer_from_render import predict
                motors=predict(system.controls[2],row,system.ref,system.top)[1]
                cmd,field=[batchval(op(motors,s)) for op in system.controls[3:]]
            system.info=im,m0,pose[s],tf[s],cmd,field
            system.fixed=cache[uid][4][s];system.arm=cache[uid][5][s]
            system.n=0;system.last=None;system.past=[];system.views=[]
            adjusted,gate=system.process(prefix[history:],False)
            target=prefix.clone()
            target[lo:]=adjusted[lo-history:]
            area=gate[lo-history:].mean().item()
            system.info=system.fixed=system.arm=None
        with torch.autocast('cuda',dtype=vae.dtype):
            video=torch.stack((prefix,target)).permute(0,4,1,2,3).contiguous(memory_format=torch.channels_last_3d)
            codes=vae.model.encode(video.mul(2).sub(1),vae.scale,chunk_frames=8).float()
        diff=(codes[1]-codes[0])[:,l:l+2]
        return diff,area,key(row),start
    def forward(self,latents,cond_seq,**kw):
        nonlocal coefficient,step
        assert not kw.get('return_pred') and not kw.get('return_clean_mask')
        kw['return_clean_mask']=True
        flow,x0,_,clean=main(self,latents,cond_seq,**kw)
        vae,windows=current
        t=self.batch_times
        _,ts,flags=self._build_chunk_sampling_schedule(2,t.device,t.dtype,n_context_chunks=0,effective_steps=24)
        bands=ts[flags[:,0],0][17:23].float()
        eligible=(t[:,1::2]>0)&(t[:,1::2]<=bands[0])&~clean[:,1::2].bool()
        for b,window in enumerate(windows):
            p=Path(window[0]); row=train[p.parent.name.rsplit('_',1)[0]]
            eligible[b] &= torch.arange(16,device=t.device)*8+5+int(p.stem)<=length(row)
        step+=1
        if not eligible.any():
            print('[Teacher] no eligible block',step)
            return flow
        # One complete block per microbatch, rotate the preferred noise levels.
        which=(step-1)%6
        delta=(t[:,1::2]-bands[which]).abs()
        i=delta.masked_fill(~eligible,float('inf')).flatten().argmin().item()
        b,l=i//16,(i%16)*2
        diff,area,idx,start=correction(vae,windows[b],x0[b:b+1].detach(),l)
        x=x0[b,:,l:l+2].float()
        # The target cannot receive gradients. The original prediction remains differentiable.
        mask=(1-clean[b,l:l+2].float())[None,:,None,None]
        teacher=x.detach()+diff
        aux=((x-teacher).square()*mask).mean()
        assert torch.isfinite(aux)
        if aux.item()==0:
            print('[Teacher] no visible correction',step)
            return flow
        if coefficient is None:
            probe=EdgeProbe(self.net)
            probe.add(flow,aux,1)
            coefficient=probe.finish()
            del probe
            (folder/'teacher.json').write_text(json.dumps(dict(weight=coefficient,calibrated='first active microbatch',target='local clean latent residual',schedule=bands.tolist())))
        assert x.requires_grad and not teacher.requires_grad
        print('[Teacher]',step,idx,start,l,round(t[b,l+1].item(),6),round(area,5),flow.item(),aux.item(),coefficient*aux.item(),flush=True)
        return flow+coefficient*aux
    cls.forward=forward
