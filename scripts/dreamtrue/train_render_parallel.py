"""Data-parallel MiniWorld run with the existing RoboTwin command render.
Keep global batches of 16, stock random training windows and frozen VAE encoding.
A peer VAE can prefetch the next local batch; pause/resume only at optimizer boundaries.
"""
import argparse, contextlib, os, random, signal, time, sys, tempfile, json, shutil
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import probe_render_parallel as core
from miniworld import train
from miniworld.dreamtrue import RENDER_CONDITION
from miniworld.render_cache import collate_windows

class Capture:
    # The sampler fixes the crop but the dataset's photometric augmentation
    # consumes CPU RNG in the worker. Capture post-batch state at *consumption*,
    # never take the prefetched worker's latest state.
    def __init__(self,rng=None):self.rng=rng
    def first(self,worker):
        assert worker==0
        if self.rng is not None:torch.set_rng_state(self.rng)
    def batch(self,rows):
        b=collate_windows(rows);b['_aug_after']=torch.get_rng_state()
        return b

def loader(ds,sampler,rank,rng=None):
    c=Capture(rng)
    return DataLoader(ds,batch_size=2,sampler=sampler,pin_memory=True,drop_last=True,
        generator=torch.Generator().manual_seed(42+rank),num_workers=1,
        worker_init_fn=c.first,prefetch_factor=1,persistent_workers=True,collate_fn=c.batch)
def rng_capture(dev,aug):
    npstate=np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(dev),
        python=random.getstate(),numpy=(npstate[0],npstate[1].tolist(),*npstate[2:]),
        augment=aug.cpu().clone())
def rng_restore(dev,state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'],device=dev)
    random.setstate(state['python'])
    n=state['numpy'];np.random.set_state((n[0],np.asarray(n[1],dtype=np.uint32),*n[2:]))
def sync(world,device):
    torch.cuda.synchronize(device)
    if world>1:dist.barrier(device_ids=[device.index])

class RenderOnly:
    tag='render'
    def train_context(self,net,batch,frames,guide,mask):
        net.vace.condition(guide,mask)
    def signature(self):return {'variant':self.tag}
    def report(self,net):
        return torch.stack([net.vace.after[0].weight.detach().float().abs().sum()])
def configure(o,model,ds,device):
    if o.variant=='d4':
        from miniworld.d4 import D4Data
        assert o.initial and o.initial.name.endswith('step_00004000.pt')
        model.requires_grad_(False)
        return D4Data(model.net,ds,device,'train')
    if o.variant=='dual_physics':
        from miniworld.d15_data import D15Data
        return D15Data(model.net,ds,device,'train')
    if o.variant=='physx_firstview':
        from miniworld.physx_firstview import FirstViewData
        return FirstViewData(model.net,ds,device,'train')
    if o.variant=='physx_transport':
        from miniworld.physx_transport import SurfaceData
        return SurfaceData(model.net,ds,device,'train')
    if o.variant in ('physx18','physx_mask'):
        from miniworld.physics_condition import Physics
        return Physics(model.net,ds,device,o.variant,'train')
    if o.variant=='pointworld18':
        from miniworld.pointworld_condition import TrainMotion
        return TrainMotion(model,ds,device)
    assert o.variant=='render'
    return RenderOnly()
def state_meta(a,model,hooks,world):
    return dict(wm_model=a.wm_model,robotwin_input=a.robotwin_input,action_digest=a.action_digest,
        trained_num_frames=a.latent_frames,df_chunk_size=a.df_chunk_size,latent_frames=a.latent_frames,
        use_pose_cond=bool(a.use_pose_cond),use_action_cond=False,cond_dim=int(a.cond_dim),
        cond_per_token=bool(a.cond_per_token),timestep_baseshift=float(a.timestep_baseshift),
        timestep_shift=float(model.timestep_shift),dreamtrue=a.dreamtrue,render_condition=RENDER_CONDITION,
        vace_layers=list(model.net.vace.layers),shared_window_seed=a.shared_window_seed,
        world_size=world,global_batch_size=16,**hooks.signature())
def atomic_json(path,value):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)
def save(o,meta,model,optim,step,seed,local_rng,rank,world,device):
    start=time.perf_counter()
    if world>1:
        states=[None]*world
        dist.all_gather_object(states,local_rng)
    else:states=[local_rng]
    epoch,skip=divmod(step,30)
    path=o.work/f'epoch_{epoch:04d}_step_{step:08d}.pt'
    if rank==0:
        state=dict(model=model.state_dict(),optimizer=optim.state_dict(),epoch=epoch,global_step=step,meta=meta,
                   batches_seen=skip*8,samples_seen=skip*16,shuffle_seed=seed,rng_by_rank=states)
        if path.exists():raise FileExistsError(path)
        tmp=path.with_suffix('.pt.partial')
        with tmp.open('wb')as f:
            torch.save(state,f)
            f.flush();os.fsync(f.fileno())
        # Headers, shape metadata and resumability are checked before evaluation sees this checkpoint.
        x=torch.load(tmp,map_location='cpu',mmap=True,weights_only=True)
        assert x['global_step']==step and x['meta']==meta and len(x['rng_by_rank'])==world
        assert len(x['optimizer']['param_groups'])==len(optim.param_groups)
        assert tuple(x['model'])==tuple(state['model'])
        del x
        tmp.replace(path)
        pointer=o.work/'last.pt.partial'
        if pointer.exists():raise FileExistsError(pointer)
        os.link(path,pointer);pointer.replace(o.work/'last.pt')
        print('[Checkpoint] saved',path,path.stat().st_size,'elapsed',round(time.perf_counter()-start,2),flush=True)
    sync(world,device)
    return path
def restore(ckpt,meta,model,optim,rank,device,expand_single=False):
    x=torch.load(ckpt,map_location='cpu',mmap=True,weights_only=True)
    expand=expand_single and x['meta']['world_size']==1
    if expand:
        assert meta['world_size']==4 and meta['global_batch_size']==16
        assert len(x['rng_by_rank'])==1 and x['batches_seen']==x['global_step']%30*8
    expected=dict(meta,world_size=1) if expand else meta
    assert x['meta']==expected,'mismatched data or model'
    global_step=int(x['global_step']);seed=x['shuffle_seed']
    assert x['epoch']==global_step//30 and x['samples_seen']==global_step%30*16
    model.load_state_dict(x['model'],strict=True);optim.load_state_dict(x['optimizer'])
    if expand and rank:
        # The original RNG stream continues on rank zero. Use reproducible,
        # independent noise and augmentation on the three new ranks.
        key=(int(seed)+global_step*16+rank)%(2**63)
        torch.manual_seed(key);random.seed(key);np.random.seed(key%(2**32))
        aug=torch.Generator().manual_seed(key+4).get_state()
    else:
        state=x['rng_by_rank'][rank]
        rng_restore(device,state)
        aug=state['augment']
    print('RESUMED',rank,global_step,flush=True)
    return global_step,seed,aug
def configure_launch(o,a,launch,meta,seed):
    # All on-disk paths continue to use the original MiniWorld layout.
    settings=dict(launch)
    argv=launch['args'].copy()
    for k,v in [('output_dir',o.work),('gradient_accumulation_steps',a.gradient_accumulation_steps),
                ('num_workers',1),('pause_file',o.work/'pause.request')]:
        argv[argv.index('--'+k)+1]=str(v)
    if o.variant=='d4':
        argv.remove('--use_muon')
        argv[argv.index('--lr')+1]=str(a.lr)
        settings['frozen_checkpoint']=str(o.initial)
        settings['init']=['--load_pretrained',str(o.initial)]
        settings['optimizer']='AdamW'
    settings.update(args=argv,run=str(o.work),distributed=meta,paired_shuffle_seed=seed,target=o.target,save_steps=o.save,
        devices=os.environ.get('CUDA_VISIBLE_DEVICES'),compile_blocks=o.compile,vae_peer=o.peer,init_source=str(o.initial or a.load_pretrained))
    if 'physx_version' in meta:
        # B's historical restart and memory measurements are not part of D.
        for name in ('startup_memory_probe','resume_step','resume_from_micro_batch',
                     'resume_memory_probe','cache_memory_probe','shared_windows_from_step'):
            settings.pop(name,None)
        settings['shared_windows_from_step']=0
        trial=os.environ.get('PHYSX_TRIAL_STATS')
        if trial and not o.trial:
            stats=json.loads(Path(trial).read_text())
            assert stats['exit']==0 and ','.join(map(str,stats['gpu']))==settings['devices']
            settings['startup_memory_probe']=stats
        ids=list(map(int,settings['devices'].split(',')))
        n=meta['world_size']
        settings.update(session=o.work.parent.name,gpus=ids,dit_gpu=ids[:n],
                        vae_gpu=ids[n:] if o.peer else ids,gradient_accumulation=a.gradient_accumulation_steps,
                        physx_forecast=os.environ['PHYSX_FORECAST'])
        settings['args'][argv.index('--vae_device_index')+1]=str(n if o.peer else 0)
    path=o.work/'launch.json'
    if not o.trial and o.resume and (o.expand_single or (meta['world_size']==4 and (o.work/'launch_4gpu.json').exists())):
        old=json.loads(path.read_text())
        assert old['distributed']==dict(meta,world_size=1) and old['paired_shuffle_seed']==seed
        assert old['save_steps']==o.save and old['target']==o.target and meta['world_size']==4
        path=o.work/'launch_4gpu.json'
        settings['resume_from_single_step']=o.resumed_step
    if path.exists():
        old=json.loads(path.read_text())
        assert o.resume and old['distributed']==meta and old['paired_shuffle_seed']==seed
    else:atomic_json(path,settings)

def main(o):
    os.environ['MW_TRAIN_MMAP']='1'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    info=train.setup_distributed()
    rank=info['rank'];world=info['world_size']
    assert world in (1,2,4,8)and o.workers==1
    device=torch.device('cuda',info['local_rank'])
    enc=torch.device('cuda',device.index+world) if o.peer else device
    if o.peer:assert torch.cuda.device_count()==2*world
    temp=None
    if o.trial:
        assert 1<=o.target<=10 and not o.resume
        if rank==0:temp=tempfile.TemporaryDirectory(prefix='ddp-',dir=o.work)
        name=[temp.name if rank==0 else None]
        if world>1:dist.broadcast_object_list(name,src=0,device=device)
        o.work=Path(name[0])
    else:
        assert o.save and o.target==max(o.save)>0
        o.work.mkdir(exist_ok=True,parents=True)
        if not o.resume and any(o.work.glob('*.pt')):raise FileExistsError(o.work)
    assert shutil.disk_usage(o.work).free>11*2**30
    launch=json.loads((o.reference/'launch.json').read_text())
    a=core.settings(launch,world,o)
    if o.variant=='d4':
        a.use_muon=False
        a.lr=1.e-4
    torch.manual_seed(42)
    ds,sampler,_=core.data_plan(a,launch,rank,world,0)
    assert len(ds)==480 and not a.wandb
    seed=int(o.shuffle_seed)
    if world>1:time.sleep(1.5*rank)
    model,vae=core.setup(a,device,enc)
    if o.initial:
        _,init_step=train.load_pretrained(o.initial,model,None,strict=True,expected_digest=a.action_digest)
        if o.variant=='d4':assert init_step==4000,init_step
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(42)
        hooks=configure(o,model,ds,device)
    ddp,optim=core.prepare(model,a,world>1,device)
    if o.variant=='d4':
        assert all(p.requires_grad==k.startswith('net.d4.') for k,p in model.named_parameters())
        assert len(model.net.d4.layers)==8
        print('[D4] B 4000 frozen; adapter parameters',sum(p.numel() for p in model.net.d4.parameters()),flush=True)
    meta=state_meta(a,model,hooks,world)
    torch.manual_seed(42+rank);random.seed(42+rank);np.random.seed(42+rank)
    step=0;aug=None
    if o.resume:
        step,seed,aug=restore(o.work/'last.pt',meta,model,optim,rank,device,o.expand_single)
        o.resumed_step=step
    if rank==0:configure_launch(o,a,launch,meta,seed)
    sync(world,device)
    data=loader(ds,sampler,rank,aug)
    requested=[False]
    def pause(*_):requested[0]=True
    signal.signal(signal.SIGUSR1,pause)
    pause_file=o.work/'pause.request'
    print('[Ready]',rank,world,step,o.target,seed,meta['variant'],flush=True)
    fixed_rank=torch.empty((16,),device=device,dtype=torch.long)
    paused=False
    latest=None
    first=step+1
    tic=time.monotonic()
    while step<o.target and not paused:
        epoch,left=divmod(step,30)
        sampler.prepare(seed,epoch,left)
        count=min(30-left,o.target-step)
        if o.trial_resume and step<o.trial_resume:
            count=min(count,o.trial_resume-step)
        stream=core.batches(data,count*a.gradient_accumulation_steps,vae,enc,device)
        try:
            for batch_idx in range(count):
                optim.zero_grad(set_to_none=True)
                loss_sum=torch.zeros((),device=device)
                ids=[];hits=0
                d4=getattr(model.net,'d4',None)
                if d4 is not None: components=torch.zeros(3,device=device)
                dual=getattr(model.net,'dual',None)
                if dual is not None: metrics=torch.zeros(7,device=device)
                for micro in range(a.gradient_accumulation_steps):
                    batch,encoded=next(stream);aug=batch['_aug_after']
                    ids.extend(int(Path(w[0]).parent.name.split('__')[-1].split('_')[0]) for w in batch['windows'])
                    hits+=sum(m is not None for _,_,m in batch['windows'])
                    z,seq,guide,mask=encoded if encoded is not None else core.encode(vae,batch,device)
                    if (step+1==first or o.trial) and not micro:
                        print('INPUT',rank,step+1,ids,round(z.float().square().mean().item(),6),round(guide.float().square().mean().item(),6),flush=True)
                    last=micro+1==a.gradient_accumulation_steps
                    with (contextlib.nullcontext() if last or world==1 else ddp.no_sync()):
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            hooks.train_context(model.net,batch,z,guide,mask)
                            loss=ddp(z,seq,history_len=a.history_len,return_pred=False,return_clean_mask=False)
                        if dual is not None:
                            if o.trial and not micro and world==1 and os.getenv('D15_PROBE'):
                                # Probe gradients where the streams meet; never change parameters.
                                from miniworld.dual_physics import verify_gradients
                                verify_gradients(dual,loss)
                            metrics+=torch.cat([loss.detach().float().view(1),dual.state_loss.detach().view(1),
                                dual.coverage.view(1),dual.parts.detach()])/a.gradient_accumulation_steps
                            loss=loss+hooks.weight*dual.state_loss
                        if d4 is not None:
                            components+=torch.cat([loss.detach().float().view(1),d4.loc.detach()])/a.gradient_accumulation_steps
                            loss=loss+.3*d4.loc.sum()
                        (loss/a.gradient_accumulation_steps).backward()
                    loss_sum+=loss.detach().float()/a.gradient_accumulation_steps
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),a.grad_clip,error_if_nonfinite=True)
                if step+1==first:
                    absent=[s for s,p in model.named_parameters() if p.requires_grad and p.grad is None]
                    assert not absent,absent[:10]
                if d4 is not None:
                    if world>1:
                        dist.all_reduce(components); components/=world
                    if not rank:print('[D4] flow/read/write',components.tolist(),flush=True)
                    if o.trial:
                        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                        gs=torch.stack([torch.stack([p.weight.grad.float().norm() for p in
                                (layer.read_key,layer.write_key,layer.kinematics[0],layer.project[-1])]) for layer in d4.layers])
                        print('[D4] 8 layers min grad read/write/physics/project',gs.amin(0).tolist(),flush=True)
                        assert (gs>0).all()
                if o.trial and o.variant=='physx_firstview' and step==1:
                    branch=model.net.firstview
                    for name,layer in [('point',branch.encode[0]),('projection',branch.spatial[0]),('temporal',branch.temporal)]:
                        size=layer.weight.grad.detach().float().norm().item()
                        print('[FirstView] gradient',name,size,flush=True)
                        assert size>0 and np.isfinite(size)
                optim.step();step+=1
                pause_flag=torch.tensor(int(requested[0] or (rank==0 and pause_file.exists())),device=device)
                if world>1:
                    dist.all_reduce(loss_sum);loss_sum/=world
                    if dual is not None:
                        dist.all_reduce(metrics);metrics/=world
                    dist.all_reduce(pause_flag,op=dist.ReduceOp.MAX)
                    dist.all_gather_into_tensor(fixed_rank,torch.tensor(ids,device=device,dtype=torch.long))
                    assert len(set(fixed_rank.tolist()))==16
                    if o.trial or step==first or step%100==0:
                        sig=torch.cat([grad.reshape(1),hooks.report(model.net)])
                        lo,hi=sig.clone(),sig.clone()
                        dist.all_reduce(lo,op=dist.ReduceOp.MIN);dist.all_reduce(hi,op=dist.ReduceOp.MAX)
                        torch.testing.assert_close(lo,hi,atol=1.e-5,rtol=1.e-5)
                else:assert len(set(ids))==16
                paused=bool(pause_flag.item())
                end=time.monotonic()
                if rank==0 or o.trial:
                    live_step=f" global_step={step}" if dual is not None else ""
                    print(f'[Train] epoch={epoch} step={step}{live_step} loss={loss_sum.item():.7f} lr={optim.param_groups[0]["lr"]:.2e} seconds_per_step={end-tic:.3f} rank={rank} grad={float(grad):.6f} cached={hits} peak={torch.cuda.max_memory_reserved()//2**20}',flush=True)
                    if dual is not None:
                        print('[D1.5]',step,'flow/state/coverage/normalized_p,R,v,w',metrics.tolist(),
                              'correction_norm',float(dual.correction.weight.norm()),flush=True)
                    if meta['variant'] in ('pointworld18','physx18','physx_mask','physx_transport','physx_firstview') and (o.trial or step==first or step%100==0):
                        print(meta['variant'],'condition weight norm',float(sig[1]) if world>1 else float(hooks.report(model.net)[0]),flush=True)
                tic=end
                due=step in o.save or step==o.target or step==o.trial_resume or paused
                if due:
                    latest=save(o,meta,model,optim,step,seed,rng_capture(device,aug),rank,world,device)
                    if paused:break
        finally:
            stream.close()
        if o.trial_resume and step==o.trial_resume:
            del data
            step,seed,aug=restore(latest,meta,model,optim,rank,device)
            data=loader(ds,sampler,rank,aug)
    if rank==0:
        if paused:
            if pause_file.exists():pause_file.unlink()
            print('[Pause]',step,flush=True)
        else:print('[Complete]',step,flush=True)
    sync(world,device)
    del data
    train.cleanup_distributed(world>1)
    if temp:temp.cleanup()
    if paused:raise SystemExit(75)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--variant',required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--stride',type=int,default=0)
    p.add_argument('--compile',action='store_true');p.add_argument('--peer',action='store_true')
    p.add_argument('--trial',action='store_true');p.add_argument('--trial-resume',type=int)
    p.add_argument('--initial',type=Path);p.add_argument('--resume',action='store_true')
    p.add_argument('--target',type=int,required=True);p.add_argument('--save',type=int,nargs='*',default=[])
    p.add_argument('--shuffle-seed',required=True,type=int)
    p.add_argument('--expand-single',action='store_true',help='Resume a single-rank optimizer on four ranks, preserving global batch 16')
    opt=p.parse_args()
    if opt.expand_single:assert opt.resume and not opt.trial
    if opt.trial_resume:assert opt.trial and 0<opt.trial_resume<opt.target
    main(opt)

