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
    info=train.setup_distributed()
    rank,world=info['rank'],info['world_size']
    assert world==4 and torch.cuda.device_count()==8
    device=torch.device('cuda',info['local_rank'])
    enc=torch.device('cuda',device.index+world)
    work=Path(os.environ['dwork'])
    launch=json.loads((Path(os.environ['bref'])/'launch.json').read_text())
    o=SimpleNamespace(work=work,variant='dual_physics',stride=0,compile=False)
    a=core.settings(launch,world,o)
    torch.manual_seed(42)
    ds,sampler,_=core.data_plan(a,launch,rank,world,0)
    assert len(ds)==480 and not a.wandb
    time.sleep(1.5*rank)
    model,vae=core.setup(a,device,enc)
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(42)
        hooks=tr.configure(o,model,ds,device)
    ddp,optim=core.prepare(model,a,True,device)
    meta=tr.state_meta(a,model,hooks,world)
    step,seed,aug=tr.restore(work/'last.pt',meta,model,optim,rank,device)
    assert step>0 and abs(hooks.weight-.01)<1e-8
    tr.sync(world,device)
    dual=model.net.dual
    dual.probe=True
    data=tr.loader(ds,sampler,rank,aug)
    sampler.prepare(seed,0,0)
    nb=4
    stream=core.batches(data,nb*2,vae,enc,device)
    rows=[]
    head=dual.correction.weight
    params=[(n,w)for n,w in model.net.blocks[15].named_parameters() if w.requires_grad and w.ndim==2]
    name,w=next(((n,p)for n,p in params if 'qkv' in n),params[0])
    if not rank: print('Loaded',step,'block16',name,'state_weight',hooks.weight,flush=True)
    for ix in range(nb):
        totals=torch.zeros(9,device=device,dtype=torch.float64)
        weights=torch.zeros((2,*w.shape),device=device,dtype=torch.float32)
        out=torch.zeros((6,*head.shape),device=device,dtype=torch.float32)
        for micro in range(2):
            batch,(z,seq,guide,mask)=next(stream)
            with ddp.no_sync():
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
        for val in [totals,out,weights]:
            dist.all_reduce(val)
        totals[3:]/=world*2;totals[:3]/=(world*2)**2
        weights/=world*2;out/=world*2
        row=dict(batch=ix,flow=totals[3].item(),state=totals[4].item(),parts=totals[5:].tolist(),
            feature16=stats(totals[:3]),parameter16=stats(dots(*weights)),correction=stats(dots(out[0],out[1])),
            part_head=[stats(dots(out[0],part),.0025) for part in out[2:]],
            relative_sum_error=float((out[1]-out[2:].mean(0)).norm()/out[1].norm().clamp_min(1e-20)))
        rows.append(row)
        peak=torch.tensor([torch.cuda.max_memory_reserved(dev)//2**20 for dev in (device,enc)],device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if not rank:
            print('Batch',ix,'MiB',peak.tolist(),'relative',[row[k]['weighted_ratio']for k in ('correction','feature16','parameter16')],flush=True)
            tr.atomic_json(work/f'gradient_step_{step:08d}.json',dict(step=step,seed=seed,epoch=0,world=world,global_batch=16,
                parameter16=name,weight=hooks.weight,runs=rows))
        if not ix:
            free=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
            shm=os.statvfs('/dev/shm')
            assert free>4096 and shm.f_bavail*shm.f_frsize>1024**3
        del weights,out
    stream.close()
    if hasattr(dual.engine,'close'):dual.engine.close()
    dist.destroy_process_group()

if __name__=='__main__':main()
