"""Bgram feedback in round 19 (full or Euler) or rounds 19-24 (Euler).
Uses the unmodified sampler's velocity callback and the committed VAE stream.
The six source IDs were fixed by picking the first perturbation of each task.
"""
from pathlib import Path
import sys,os,copy,json,time,contextlib,math
import torch
import torch.nn.functional as F
from miniworld import sample
from miniworld.vae.wan22_vae import patchify
from miniworld.retrieve_clean_latent import DiffusionForcingDenoiser
from rgb_io import rows,key,robot,sha
from sample_actor_view import suite,base_model,observe,anchor,batchval,byte,addr
from emit_actor_layers import inputs_for
from transfer_from_render import (objects,predict,solve_pose,commands,response_motion,
                                  center,update,prepare)
from evaluate_layer_variants import models

TRIAL=Path(os.environ["trial"])
OUT=Path(os.environ["out"])
IDS=(920040,920090,920140,920190,920240,920290)
MODE=os.environ.get("BGRAM_FEEDBACK","round19")
VERSION={"round19":"Bgram19: a single correction to x0, Euler time fraction, no post.",
         "full19":"Bgram19: add the full encoded difference to the Euler update once.",
         "repeat19":"Bgram19-24: re-estimate clean patch and apply the current Euler fraction each round."}[MODE]
if MODE!="round19":
    TRIAL=TRIAL/MODE
    TRIAL.mkdir(exist_ok=True)
def clone_cache(l):
    return [x.clone() if torch.is_tensor(x) else x for x in l]

@contextlib.contextmanager
def renderer_precision():
    original=torch.get_float32_matmul_precision()
    allow=torch.backends.cudnn.allow_tf32
    try:
        with torch.autocast("cuda",enabled=False):
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.allow_tf32=True
            yield
    finally:
        torch.set_float32_matmul_precision(original)
        torch.backends.cudnn.allow_tf32=allow

def localize(raw,patches,origins,corrected):
    # Bgram's predicted visible mask (not an annotation). Include the 7px
    # neighborhood used by AlignedRadiance; leave the rest of the canvas alone.
    mask=F.max_pool2d(patches[...,3].float()[:,None]/255,15,1,7)
    field=raw.new_zeros((len(raw),240,320,1))
    field[addr(origins.long())]=mask.permute(0,2,3,1)
    return raw+field*(corrected-raw),field

class Fusion:
    def __init__(self):
        self.actor=base_model()
        self.controls=suite()
        self.system=objects()
        self.emit=models("Bgram")

    def setup(self,r):
        # Inputs are exactly the first observation and commanded FK.
        self.info=inputs_for(r,self.controls)
        im,_,pose,*_=self.info
        self.ref,self.top=anchor(self.controls[0],im,batchval(robot(r,[0])))
        self.ref8=byte(self.ref)
        loc,srv,self.camera,self.field,self.walker=self.system
        torch.set_float32_matmul_precision("highest")
        code,q,B,_,error=self.field.match(self.ref,self.top,pose[0,3:6])
        tau=(.53-error).clamp(0.,.23)/.23
        self.fixed=center(pose,pose[:,3:6]*(1.-tau)+q[None]*tau)
        torch.set_float32_matmul_precision("high")
        correction=predict(srv,r,self.ref,self.top)[0]
        signal,fk=commands(r)
        self.arm=torch.from_numpy(response_motion(signal,fk,correction)).cuda()
        self.which=code.reshape(1),B.reshape(1,3,3),error.reshape(1)
        self.last=None;self.n=0
        self.past=[];self.views=[]
    def process(self,rgb,commit):
        # A speculative chunk never updates the cached history.
        raw=rgb.flip(-1).permute(0,3,1,2).contiguous()
        prev=torch.cat([self.last if self.last is not None else raw[:1],raw[:-1]])
        im,m0,pose,tf,cmd,field=self.info
        n=self.n;end=n+len(raw);s=slice(n,end)
        y,x,uv,origin=observe(self.actor,raw,prev,(im,m0,pose[s],tf[s],cmd[s],field[s]),self.top)
        packet=(y,x,uv,origin,self.fixed[s],self.ref,self.top)
        match=tuple(k.expand(len(raw),*k.shape[1:])for k in self.which)
        view=solve_pose(self.camera,self.field,(packet,match,self.arm[s]))[0][-1]
        if commit:
            self.last=raw[-1:].clone()
            self.past.append((x,origin))
            self.views.append(view);self.n=end
            return
        # Estimate a causal pose using the real completed prefix and this round's preview only.
        full=torch.cat([p[0] for p in self.past]+[x])
        org=torch.cat([p[1] for p in self.past]+[origin])
        physical=prepare((full,None,None,self.ref8,org,pose[:end],self.top,tf[:end],None,None),self.walker)
        viewed=torch.cat(self.views+[view])
        z=update(viewed[::4],physical)[s]
        g=torch.zeros(len(raw),device=raw.device,dtype=torch.long)
        pack=(x,uv,g,self.ref8,origin.float(),pose[s],self.top.float(),tf[s],g[:1],g.new_tensor([len(g)]))
        output=self.emit((y,pack),(z,*self.which))
        fixed=torch.as_tensor(output,device=raw.device).flip(-1).float()/255
        return localize(rgb,x,origin,fixed)

def qrgb(rgb):
    # The exact truncation and channel order used by miniworld.sample.
    return ((rgb[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).byte().float()/255

class Feedback:
    def __init__(self,r,vae,first,denoiser,fusion):
        self.r=r
        self.vae=vae
        self.first=first
        self.fusion=fusion
        self.count={}
        self.stats=[]
        self.enc=None
        _,ts,flags=denoiser._build_chunk_sampling_schedule(2,first.device,first.dtype,
                                              n_context_chunks=0,effective_steps=24)
        schedule=ts[flags[:,0],0]
        assert len(schedule)==24
        self.tail=schedule[17:].float()
        assert len(self.tail)==7 and self.tail[-1].item()==0.
        with renderer_precision():
            self.fusion.setup(r)
    def preview(self,start,z):
        # Copy caches only, sharing frozen VAE weights with the normal streaming decoder.
        m=copy.copy(self.vae.model)
        assert m._stream_frame_idx==start
        m._feat_map=clone_cache(m._feat_map)
        with torch.autocast("cuda",dtype=self.vae.dtype):
            return qrgb(m.decode_stream_step(z).float())
    def encode(self,frames,commit):
        # Same patchify, 1+4k grouping and scaling as WAN2.2 encode.
        m=self.vae.model
        cache=clone_cache(self.enc) if self.enc is not None else [None]*m._enc_conv_num
        first=self.enc is None
        assert (len(frames)-int(first))%4==0
        with torch.autocast("cuda",dtype=self.vae.dtype):
            x=patchify(frames.permute(3,0,1,2)[None].contiguous()*2-1,patch_size=2)
            slices=([(0,1)] if first else [])+[(a,a+4) for a in range(int(first),len(frames),4)]
            h=[m.encoder(x[:,:,a:b],feat_cache=cache,feat_idx=[0]) for a,b in slices]
            if commit:
                self.enc=cache
                return
            mu=m.conv1(torch.cat(h,dim=2)).chunk(2,dim=1)[0]
            scale=self.vae.scale
            return ((mu-scale[0].view(1,m.z_dim,1,1,1))*scale[1].view(1,m.z_dim,1,1,1)).float()
    @torch.inference_mode()
    def commit(self,frames):
        committed=qrgb(frames)
        self.encode(committed,True)
        with renderer_precision():
            self.fusion.process(committed,True)
    @torch.inference_mode()
    def __call__(self,current,updated,velocity,t,index):
        self.count[index]=self.count.get(index,0)+1
        j=self.count[index]-1
        if j and MODE!="repeat19":return updated
        cur,nxt=self.tail[j:j+2]
        assert torch.allclose(t.float(),cur.expand_as(t),atol=.0001,rtol=0)
        clean=current+t*velocity
        begin=0 if index==1 else index
        assert self.fusion.n==max(0,4*begin-3)
        preview=self.preview(begin,torch.cat([self.first,clean],2) if index==1 else clean)
        with renderer_precision():
            corrected,gate=self.fusion.process(preview,False)
        # The first observed frame is pinned and cannot be altered.
        if index==1:corrected[0]=preview[0]
        diff=(self.encode(corrected,False)-self.encode(preview,False))[:,:,-clean.shape[2]:]
        # z_next = z + (t-t_next)*v; v = (x0-z)/t. No tuning of strength.
        delta=diff if MODE=="full19" else diff*(1.-nxt/cur)
        assert delta.shape==updated.shape and torch.isfinite(delta).all()
        answer=(updated.float()+delta).to(updated.dtype)
        self.stats.append([int(index),float(cur),float(nxt),float(gate.mean()),
                           float(diff.norm()),float((answer-updated).norm()),float((updated-current).norm())])
        if len(self.stats)<= (6 if MODE=="repeat19" else 1):print(MODE,key(self.r),19+j,self.stats[-1],flush=True)
        return answer

def run(launch=None,inbox=None,dest=None):
    if launch is None:return run_six()
    return sample_rows(launch,inbox,dest,[])

def run_six():
    selected=set(map(int,sys.argv[1:]))
    assert selected and selected.issubset(IDS)
    inbox=[r for r in rows('test') if r["source_episode_index"] in selected]
    assert len(inbox)==len(selected)
    dest=TRIAL/'round19'
    assert all(not (dest/'pred'/r['task']/f"episode{r['source_episode_index']}.mp4").exists()for r in inbox)
    launch=json.loads((OUT/'4000step/B/launch.json').read_text())
    sample_rows(launch,inbox,dest,['--episode_subset',*map(str,sorted(selected))])

def sample_rows(launch,inbox,dest,extra):
    original=DiffusionForcingDenoiser.generate_eval_latents_streaming
    args=launch['args'][3:]
    args[args.index('--sample_dir')+1]=str(dest)
    cache={}
    @torch.no_grad()
    def stream(den,latents,conditions,**kw):
        r=inbox.pop(0)
        vae=kw['stream_decoder'].vae
        assert kw['joint_guidance'] is None and kw['history_len']==1
        assert den.steps==24 and den.df_chunk_size==2 and den.df_ardiff_step==6
        assert latents.size(2)==(r['raw_length']-1)//4+1
        with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',enabled=False):
            if 'fusion' not in cache:
                cache['fusion']=Fusion()
            fb=Feedback(r,vae,latents[:,:,:1],den,cache['fusion'])
        decode=kw['stream_decoder'].step
        def record(z):
            image=decode(z)
            fb.commit(image)
            return image
        kw['stream_decoder'].step=record
        kw['joint_guidance']=fb
        kw['joint_guidance_start']=19
        t=time.monotonic()
        try:
            out=original(den,latents,conditions,**kw)
        finally:
            kw['stream_decoder'].step=decode
        assert len(fb.stats)==math.ceil(latents.size(2)/2)*(6 if MODE=='repeat19' else 1)
        assert set(fb.count.values())=={6} and all(math.isfinite(q[4]) for q in fb.stats)
        report=dict(version=VERSION,mode=MODE,source=r['source_episode_index'],key=key(r),
          frames=fb.fusion.n,seed=42,round=19,checkpoint=launch['checkpoint'],
          elapsed=time.monotonic()-t,fields=['latent_start','t','t_next','mask_area','clean_delta_l2','injected_l2','original_step_l2'],values=fb.stats)
        with (TRIAL/(key(r)+'.json')).open('w' if not extra else 'x') as f: json.dump(report,f)
        print('Bgram19',MODE,key(r),fb.fusion.n,len(fb.stats),round(report['elapsed'],2),flush=True)
        return out
    DiffusionForcingDenoiser.generate_eval_latents_streaming=stream
    sys.argv=['miniworld.sample',*args,'--robotwin_work_queue',*extra]
    sample.main()
    assert not inbox
if __name__=='__main__':
    run()
