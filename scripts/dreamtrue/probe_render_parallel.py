"""Measure data parallel render-only MiniWorld with the unmodified 12.12 B
model, official initialization, GBS 16 and Muon. Does not publish weights.
Use torchrun on a disjoint set of local devices. The data shuffle is global:
rank-local batches partition each contiguous set of 16, crops stay identical.
"""
import numpy as np
import random
import argparse,contextlib,os,time,sys,tempfile,json
from pathlib import Path
from itertools import islice
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader,RandomSampler
from miniworld import train
from miniworld.dreamtrue import attach,render_timeline
from miniworld.render_cache import WindowSampler,RenderCache,collate_windows,cached_render
from miniworld.vae.codec import load_wan22_vae,vae_encode

class RankWindows:
    def __init__(self,ds,seed,rank,size):
        self.g=torch.Generator()
        self.plan=WindowSampler(RandomSampler(ds,generator=self.g),ds.episodes,seed)
        self.rank=rank;self.size=size
    def prepare(self,seed,epoch,start_step):
        self.g.manual_seed(seed+epoch)
        self.plan.epoch=epoch
        self.plan.consumed=start_step*16
    def __iter__(self):
        for j,w in enumerate(self.plan):
            if (j//2)%self.size==self.rank:yield w
    def __len__(self):return len(self.plan)//self.size

def settings(launch,world,options):
    argv=launch['args'].copy()
    for k in ['vae_device_index','pause_file','output_dir']:
        i=argv.index('--'+k);del argv[i:i+2]
    argv[argv.index('--gradient_accumulation_steps')+1]=str(8//world)
    saved=sys.argv
    sys.argv=['train',*argv,'--output_dir',str(options.work),*launch['init']]
    cfg=train.parse_args()
    sys.argv=saved
    assert cfg.batch_size*cfg.gradient_accumulation_steps*world==16 and cfg.batch_size==2
    assert cfg.latent_frames==32 and cfg.dreamtrue=='full' and not cfg.ema
    assert cfg.lr==4e-5 and cfg.use_muon and cfg.mixed_precision=='bf16'
    cfg.wm_compact_time_conditioning=True;cfg.wm_chunk_flash_attention=True
    cfg.wm_checkpoint_stride=max(1,options.stride);cfg.wm_use_checkpoint=bool(options.stride)
    cfg.vae_channels_last=True;cfg.vae_bf16_channels_last=True;cfg.vae_encode_chunk_frames=8
    cfg.wm_compile_blocks=options.compile
    cfg.shared_window_seed=launch['shared_window_seed']
    return cfg

def data_plan(a,launch,rank,world,jobs):
    ds=train.build_dataset(a,randomize=True,color_aug=True)
    assert ds.commands and ds.action_digest==launch['action_digest']
    assert len(ds)==480 and len(ds)%16==0
    a.robotwin_input=ds.action_type;a.action_digest=ds.action_digest
    train.resolve_conditioning(a,ds)
    ds.render_root=a.dreamtrue_frames
    ds.render_cache=RenderCache(launch['render_latent_cache'],ds,a.vae_checkpoint)
    sampler=RankWindows(ds,a.shared_window_seed,rank,world)
    kw={} if jobs==0 else dict(prefetch_factor=1,persistent_workers=True)
    loader=DataLoader(ds,batch_size=2,sampler=sampler,drop_last=True,
        num_workers=jobs,pin_memory=True,collate_fn=collate_windows,**kw)
    return ds,sampler,loader
def setup(a,device,encoder=None):
    source=device if encoder is None else encoder
    with torch.cuda.device(source):
        vae=load_wan22_vae(a,device=source)
    vae.dtype=torch.bfloat16
    vae.model.to(dtype=vae.dtype)
    torch.nn.utils.convert_conv3d_weight_memory_format(vae.model,torch.channels_last_3d)
    model=train.build_denoiser(a).to(device)
    model.net.compact_time_conditioning=True
    model.net.checkpoint_stride=a.wm_checkpoint_stride
    model.net.chunk_flash_attention=True
    train.load_pretrained(a.load_pretrained,model,None,strict=True,robotwin_action_init=a.robotwin_action_init)
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(42)
        attach(model.net,'full')
    return model,vae
def prepare(model,a,distributed,device):
    model.train()
    if hasattr(model.net,'d4'):
        optim=torch.optim.AdamW(model.net.d4.parameters(),lr=a.lr,weight_decay=a.weight_decay,fused=True)
    else:optim=train.build_optimizer(a,model)
    assert {id(p)for p in model.parameters()if p.requires_grad}=={id(p)for g in optim.param_groups for p in g['params']}
    if a.wm_compile_blocks:
        for block in [*model.net.blocks,*model.net.vace.blocks]:block.compile(dynamic=False)
    ddp=DistributedDataParallel(model,device_ids=[device.index],output_device=device.index,
            gradient_as_bucket_view=True,broadcast_buffers=False,bucket_cap_mb=64) if distributed else model
    return ddp,optim
@torch.no_grad()
def encode(vae,batch,dev):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x=batch['videos'].to(dev,non_blocking=True).permute(0,4,1,2,3).contiguous(memory_format=torch.channels_last_3d)
        z=vae_encode(vae,x,chunk_frames=8).contiguous()
        rgbd,m=cached_render(vae,batch['windows'],dev)
        seq=render_timeline(z,m[:,0])
    return z,seq,rgbd,m

def batches(loader,steps,vae,src,device):
    # One immutable, augmented RGB window in flight. The VAE has no trainable
    # state, runs on its own device and never shares any RNG with the denoiser.
    it=iter(loader)
    if src==device:
        for _ in range(steps):
            yield next(it),None
        return
    from miniworld.vae.prefetch import prefetch_latents
    def prepare_batch(batch):
        z,seq,guide,mask=encode(vae,batch,src)
        return z,(seq,guide,mask),None
    inputs=((batch,batch) for batch in islice(it,steps))
    for batch,(z,(seq,guide,mask),_,_) in prefetch_latents(inputs,prepare_batch,encoder_device=src,model_device=device):
        yield batch,(z,seq,guide,mask)

def probe(options):
    os.environ['MW_TRAIN_MMAP']='1'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    info=train.setup_distributed()
    rank=info['rank'];world=info['world_size']
    assert world in (1,2,4,8)
    device=torch.device('cuda',info['local_rank'])
    def sync():
        torch.cuda.synchronize()
        if world>1:dist.barrier(device_ids=[device.index])
    launch=json.loads((options.reference/'launch.json').read_text())
    a=settings(launch,world,options)
    torch.manual_seed(42)
    ds,sampler,loader=data_plan(a,launch,rank,world,options.workers)
    ckpt=next(options.reference.glob('*_step_00004000.pt'))
    shuffle_seed=int(torch.load(ckpt,map_location='cpu',mmap=True,weights_only=False)['shuffle_seed'])
    sampler.prepare(shuffle_seed,0,0)
    print('CACHE',rank,ds.render_cache.path,shuffle_seed,flush=True)
    if world>1:time.sleep(1.5*rank)
    enc=torch.device('cuda',device.index+world) if options.peer else device
    if options.peer:assert torch.cuda.device_count()==2*world
    model,vae=setup(a,device,enc)
    ddp,optimizer=prepare(model,a,world>1,device)
    torch.manual_seed(42+rank)
    random.seed(42+rank)
    np.random.seed(42+rank)
    sync()
    clock=time.perf_counter()
    stream=batches(loader,options.steps*a.gradient_accumulation_steps,vae,enc,device)
    for step in range(options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss=torch.zeros((),device=device)
        hits=0;ids=[]
        events={}
        def mark(name):
            v=torch.cuda.Event(enable_timing=True)
            v.record()
            events[name]=v
        mark('start')
        for micro in range(a.gradient_accumulation_steps):
            batch,encoded=next(stream)
            mark('load'+str(micro))
            # Raw demonstrations are numbered within each task. Use global episode ids.
            ids.extend(int(Path(w[0]).parent.name.split('__')[-1].split('_')[0]) for w in batch['windows'])
            hits+=sum(m is not None for _,_,m in batch['windows'])
            z,seq,rgbd,mask=encoded if encoded is not None else encode(vae,batch,device)
            mark("vae"+str(micro))
            if step==0 and micro==0:
                print('SEEDCHECK %s ids=%s B=%.6f R=%.6f' % (rank,ids,float(z.float().square().mean()),float(rgbd.float().square().mean())),flush=True)
            last=micro+1==a.gradient_accumulation_steps
            ctx=contextlib.nullcontext() if last or world==1 else ddp.no_sync()
            with ctx:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    model.net.vace.condition(rgbd,mask)
                    loss=ddp(z,seq,history_len=a.history_len,return_pred=False,return_clean_mask=False)
                mark('forward'+str(micro))
                (loss/a.gradient_accumulation_steps).backward()
                mark('backward'+str(micro))
                batch_loss+=loss.detach()/a.gradient_accumulation_steps
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if step==0:
            absent=[name for name,p in model.named_parameters()if p.requires_grad and p.grad is None]
            assert not absent,absent[:8]
        optimizer.step()
        mark('opt')
        if world>1:
            dist.all_reduce(batch_loss);batch_loss/=world
            samples=torch.tensor(ids,device=device)
            unique=torch.empty((16,),device=device,dtype=samples.dtype)
            dist.all_gather_into_tensor(unique,samples)
            assert len(set(unique.tolist()))==16
            # Model parameters and gradient scale must agree across all ranks.
            signal=torch.stack([grad,model.net.vace.after[0].weight.float().abs().sum()])
            lo,hi=signal.clone(),signal.clone()
            dist.all_reduce(lo,op=dist.ReduceOp.MIN);dist.all_reduce(hi,op=dist.ReduceOp.MAX)
            torch.testing.assert_close(lo,hi,atol=1e-5,rtol=1e-5)
        sync()
        end=time.perf_counter()
        times=list(events.values())
        dt=[round(u.elapsed_time(v)*.001,3) for u,v in zip(times,times[1:])]
        record=['STEP',rank,step+1,'wall',round(end-clock,3),'loss',round(batch_loss.item(),6),'grad',round(float(grad),4),
              'hits',hits,'peak',int(torch.cuda.max_memory_allocated()/2**20),'reserved',int(torch.cuda.max_memory_reserved()/2**20),'seconds',*dt]
        print(' '.join(map(str,record)),flush=True)
        clock=end
    if not rank:
        # Anonymous preflight file exercises full save without publishing a trial checkpoint.
        with tempfile.TemporaryFile(dir=options.work) as temp:
            start=time.perf_counter()
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=0,global_step=options.steps),temp)
            temp.flush();os.fsync(temp.fileno())
            print('SAVED_BYTES',temp.tell(),'save_sec',time.perf_counter()-start,flush=True)
    sync()
    train.cleanup_distributed(world>1)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',required=True,type=Path);p.add_argument('--work',required=True,type=Path)
    p.add_argument('--workers',type=int,default=0);p.add_argument('--stride',type=int,default=0)
    p.add_argument('--compile',action='store_true')
    p.add_argument('--peer',action='store_true')
    p.add_argument('--steps',type=int,default=3)
    args=p.parse_args()
    assert 1<=args.steps<=10 and 0<=args.workers<=2
    probe(args)
