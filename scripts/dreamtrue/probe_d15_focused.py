"""Read-only D1.5 state/flow gradient comparison on synchronized global batches."""
import os,time,json,math,random
from pathlib import Path
from types import SimpleNamespace
import torch,torch.distributed as dist
import train_render_parallel as tr
from train_render_parallel import train,core
import numpy as np

def dots(u,v):
    u=u.detach().float().flatten(); v=v.detach().float().flatten()
    return torch.stack((u.dot(u),v.dot(v),u.dot(v))).double()
def stats(d,coef=.01):
    aa,bb,ab=d.tolist()
    assert all(math.isfinite(t)for t in (aa,bb,ab)) and aa>0
    return dict(flow=math.sqrt(aa),state=math.sqrt(bb),weighted_ratio=coef*math.sqrt(bb/aa),cos=ab/max(math.sqrt(aa*bb),1e-40))
def main():
    os.environ['MW_TRAIN_MMAP']='1'
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    device=enc=torch.device('cuda',0)
    rank=0;world=1
    torch.cuda.set_device(device)
    work=Path(os.environ['dwork'])
    launch=json.loads((Path(os.environ['bref'])/'launch.json').read_text())
    o=SimpleNamespace(work=work,variant='dual_physics',stride=1,compile=False)
    a=core.settings(launch,world,o)
    torch.manual_seed(42)
    ds,sampler,_=core.data_plan(a,launch,rank,world,0)
    assert len(ds)==480 and not a.wandb
    model,vae=core.setup(a,device,enc)
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(42)
        hooks=tr.configure(o,model,ds,device)
    meta=tr.state_meta(a,model,hooks,4)
    ckpt=torch.load(work/'last.pt',map_location='cpu',mmap=True,weights_only=True)
    assert ckpt['meta']==meta
    step=ckpt['global_step'];seed=ckpt['shuffle_seed']
    model.load_state_dict(ckpt['model'],strict=True)
    tr.rng_restore(device,ckpt['rng_by_rank'][0])
    aug=ckpt['rng_by_rank'][0]['augment']
    del ckpt
    assert step==186 and abs(hooks.weight-.01)<1e-8
    model.train().requires_grad_(False)
    model.net.use_checkpoint=True;model.net.checkpoint_stride=1
    # Keep pre-physics blocks outside reentrant checkpointing for autograd.grad.
    # The first 15 blocks have no trainable inputs, so build no graph there.
    import importlib
    module=importlib.import_module('miniworld.miniworld')
    checkpoint=module.checkpoint
    def probe_checkpoint(block,*args,**kwargs):
        if kwargs.pop('use_reentrant',False):return block(*args,**kwargs)
        return checkpoint(block,*args,use_reentrant=False,**kwargs)
    module.checkpoint=probe_checkpoint
    dual=model.net.dual;dual.probe=True
    data=tr.loader(ds,sampler,rank,aug)
    sampler.prepare(seed,0,0)
    nb=4
    stream=core.batches(data,nb*8,vae,enc,device)
    rows=[]
    head=dual.correction.weight.requires_grad_(True)
    name='attn.qkv.weight'
    w=dict(model.net.blocks[15].named_parameters())[name].requires_grad_(True)
    print('Loaded',step,'block16',name,'state_weight',hooks.weight,flush=True)
    for ix in range(nb):
        totals=torch.zeros(9,device=device,dtype=torch.float64)
        weights=torch.zeros((2,*w.shape),device=device,dtype=torch.float32)
        out=torch.zeros((6,*head.shape),device=device,dtype=torch.float32)
        for micro in range(8):
            batch,_=next(stream)
            z,seq,guide,mask=core.encode(vae,batch,device)
            with torch.enable_grad():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    hooks.train_context(model.net,batch,z,guide,mask)
                    loss=model(z,seq,history_len=a.history_len,return_pred=False,return_clean_mask=False)
                x=dual.probe_features
                targets=(x,head,w)
                fx,fh,fw=torch.autograd.grad(loss,targets,retain_graph=True)
                for j,part in enumerate(dual.parts.unbind()):
                    out[j+2]+=torch.autograd.grad(part,head,retain_graph=True)[0].detach().float()
                ax,ah,aw=torch.autograd.grad(dual.state_loss,targets)
                totals[:3]+=dots(fx,ax)
                totals[3:]+=torch.cat([loss.detach().reshape(1),dual.state_loss.detach().reshape(1),dual.parts.detach()]).double()
                out[0]+=fh.float();out[1]+=ah.float()
                weights[0]+=fw.float();weights[1]+=aw.float()
                del targets,x,loss,fx,ax,fw,aw
            if ix==0 and micro==0:
                avail=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
                print("Pilot MiB",torch.cuda.max_memory_reserved()//2**20,"GPU free",torch.cuda.mem_get_info()[0]//2**20,"host free",avail,flush=True)
                assert torch.cuda.mem_get_info()[0]>3*1024**3 and avail>6000
        totals[3:]/=world*8;totals[:3]/=(world*8)**2
        weights/=world*8;out/=world*8
        row=dict(batch=ix,flow=totals[3].item(),state=totals[4].item(),parts=totals[5:].tolist(),
            feature16=stats(totals[:3]),parameter16=stats(dots(*weights)),correction=stats(dots(out[0],out[1])),
            part_head=[stats(dots(out[0],part),.0025) for part in out[2:]],
            relative_sum_error=float((out[1]-out[2:].mean(0)).norm()/out[1].norm().clamp_min(1e-20)))
        rows.append(row)
        peak=torch.tensor([torch.cuda.max_memory_reserved(dev)//2**20 for dev in (device,enc)],device=device)

        if not rank:
            print('Batch',ix,'MiB',peak.tolist(),'relative',[row[k]['weighted_ratio']for k in ('correction','feature16','parameter16')],flush=True)
            tr.atomic_json(work/f'gradient_step_{step:08d}.json',dict(step=step,seed=seed,epoch=0,world=world,global_batch=16,
                parameter16=name,weight=hooks.weight,runs=rows,checkpoint_stride=1,microbatch=2,accumulation=8))
        if not ix:
            free=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
            shm=os.statvfs('/dev/shm')
            assert free>4096 and shm.f_bavail*shm.f_frsize>1024**3
        del weights,out
    stream.close()
    if hasattr(dual.engine,'close'):dual.engine.close()
    print('Done',flush=True)


if __name__=='__main__':main()
