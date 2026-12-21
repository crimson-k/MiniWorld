"""Deterministic test of the causal image-formation network, with untouched scoring.
Allow parallel shards to be started by the user. Forecast length and row order are fixed.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from apply_registered_colour import *
from infer_first_kernel import restore as restore_kernel,emit as emit_kernel
from sample_actor_view import addr
from pathlib import Path
import subprocess
def deterministic():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32=True
from torch.nn import functional as F
@torch.no_grad()
def localized(net,package,prior,tracker,splat):
    y,pack=package
    out=y.permute(0,2,3,1).clone()
    ids=addr(pack[4].long());response=[]
    for i in torch.arange(len(y),device=y.device).split(12):
        x,uv,ref,origin,poses,_,tf=get(pack,i,(0,))
        mem=surface(splat,tracker,i,pack[2][i],origin[:,0],ref,pack[6][pack[2][i]],False)
        with torch.autocast('cuda',torch.bfloat16):
            base=prior(x[:,0],uv,ref,origin[:,0],tf[:,0])[0]
            denoised=net(x[:,0],base,mem,uv,ref)[0]
        delta=denoised-x[:,0,:3]
        response.append(delta.permute(0,2,3,1))
    out[ids]+=torch.cat(response)
    assert torch.isfinite(out).all()
    return out
from fit_record_transfer import restore as instrument
@torch.no_grad()
def expose(pic,pack,mapper,mode):
    # Rectify predicted colour falloff conservatively. Unmodified foreground support,
    # export parameters and output size. No observed frame after the first is used.
    out=pic.clamp(0.,1.).clone()
    index=addr(pack[4].long())
    clean=out[index].permute(0,3,1,2)
    prev=torch.cat([clean[:1],clean[:-1]])
    lag=torch.cat([pack[4][:1],pack[4][:-1]])
    fade=(1.-(torch.arange(128,device=pic.device)-63.5).abs()/64.).mul(6.).clamp(0.,1.)
    changes=[]
    for ids in torch.arange(len(pic),device=pic.device).split(16):
        image=clean[ids]
        observed,dev=mapper(image,prev[ids],pack[4][ids],lag[ids])
        delta=image-observed
        luma=(.114*delta[:,0:1]+.587*delta[:,1:2]+.299*delta[:,2:3])
        # A chroma value supported by only one pixel cannot be restored reliably.
        base=F.avg_pool2d(delta,3,1,1,count_include_pad=False)
        soft=F.avg_pool2d(delta,7,1,3,count_include_pad=False)
        protect=(1.-(dev-.007).clamp(0.,.04)*15.).detach()
        if mode=='neutral':d=.86*soft
        elif mode=='edge':d=.70*base+.36*(delta-base)*protect
        elif mode=='band':d=.62*base+.38*luma
        else:raise ValueError(mode)
        support=pack[0][ids,...,4].float()[:,None]/255.
        gate=F.max_pool2d(support,17,1,8)
        gate=F.avg_pool2d(gate,7,1,3)
        d=d.clamp(-.025,.025)*gate*fade[None,None,None]*fade[None,None,:,None]
        changes.append(d.permute(0,2,3,1))
    out[index]+=torch.cat(changes)
    return out.clamp(0.,1.).mul_(255.).round_().byte().cpu().numpy()
def run(step,tags,probe,full,view=False):
    from score_closed_dev import area
    deterministic()
    models=restore('associagram_3200'),pointModel('pointFine_14600'),canvas('litArmatlas_4200'),instrument()
    dev=sorted(rows('dev'),key=length,reverse=True)
    assert len(dev)==48
    if not full:
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    suffix='_cameraReview'+step+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:tag for tag in tags}
    for t in nets:(root/t).mkdir(exist_ok=False)
    start=time.monotonic()
    for i,r in enumerate(dev[:1 if probe else len(dev)]):
        packet,trace=frozen(r,step)
        pic=localized(models[0],packet,models[2],trace,models[1])
        if probe:
            again=localized(models[0],packet,models[2],trace,models[1])
            assert torch.equal(pic,again)
        for name,mode in nets.items():
            out=expose(pic,packet[1],models[-1],mode)
            if probe:assert np.array_equal(out,expose(pic,packet[1],models[-1],mode))
            video_write(root/name/(key(r)+'.mp4'),out)
        del pic
        if i%4==0:print('sealed',i,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
        del packet,trace
    del models,nets
    torch.cuda.empty_cache()
    env=os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG",None)
    scorer='score_development_full' if full else 'score_closed_dev'
    for name in [tag+suffix for tag in tags]:
        print(name)
        subprocess.run([sys.executable,'-c',f'from {scorer} import run;run({name!r},{bool(probe)!r})'],check=True,env=env)
if __name__=='__main__':run(sys.argv[1],[t for t in sys.argv[2:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

