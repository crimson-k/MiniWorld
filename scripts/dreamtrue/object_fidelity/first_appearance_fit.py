"""Adapt a learned point field using the mandatory input RGB only.
Appearance and occupancy are regularized to their pre-learned values. No images,
poses, or evaluations beyond frame zero enter the adaptation objective.
"""
from render_aligned_radiance import canvas,pointModel,restore,emit,video_write,read,deployment
from sample_actor_view import *
from clip_material_buffer import root
from moving_radiance import MovingRadiance
from torch.nn import functional as F
import time,sys,json
@torch.enable_grad()
def refine(traj,library,pack,mode):
    q,which,axes,match=traj
    flag=torch.zeros_like(which)
    cam=q[0:1,3:6].detach()
    frame=pack[3][:1].permute(0,3,1,2).float()/255.
    ref,m,full=frame[:,:3],frame[:,3:4],frame[:,4:]
    top=pack[6][:1].float()
    first=axes[:1].detach()
    model=MovingRadiance(1,library.n,library.illum).to(q.device)
    state={k:v.index_select(0,which[:1])for k,v in library.state_dict().items()}
    model.load_state_dict(state)
    model.requires_grad_(False)
    assert mode in ('anchorColors','anchorForm','anchorJoint')
    target=[]
    if mode!='anchorForm':target.append(("c",model.c,.087,.37))
    if mode!='anchorColors':target.extend([('d',model.d,.071,.34),('p',model.p,.038,.25)])
    opt=torch.optim.Adam([dict(params=[v.requires_grad_(True)],lr=lr)for k,v,lr,rg in target],fused=True)
    w=m*F.avg_pool2d(m,3,1,1)
    initial,final=None,None
    for step in range(18):
        opt.zero_grad(set_to_none=True)
        rgb,alpha,depth=model(flag,cam,first,top)
        weight=w*alpha.detach().clamp_min(.04)
        residual=((rgb-ref).square()+.009**2).sqrt()
        r=(residual.mean(1,True)*weight).sum()/weight.sum().clamp_min(32.)
        e=((full-alpha).abs()*torch.maximum(m,alpha.detach())).sum()/full.sum().clamp_min(32.)
        prior=sum(((v-state[k])/rg).square().mean()for k,v,lr,rg in target)
        loss=r+.053*e+.006*prior
        if step==0:initial=r.detach()
        final=r.detach()
        loss.backward()
        for g,(_,_,lr,_)in zip(opt.param_groups,target):g['lr']=lr*(1.-.88*step/17.)
        opt.step()
    assert torch.isfinite(loss)
    if float(final)>float(initial)or w.sum()<80:model.load_state_dict(state)
    print(mode,round(float(initial),5),round(float(final),5))
    return model.eval().requires_grad_(False),(q,flag,axes,match)
def run(tags,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high");torch.backends.cudnn.allow_tf32=True
    models=pointModel('pointFine_14600'),canvas('litArmatlas_4200')
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    step='4000'
    suffix='_firstfit'+('_dev48'if full else '')+('_probe'if probe else '')
    nets={tag+suffix:tag for tag in tags}
    method=restore('exposureLearndisturbed_5200')
    for tag in nets:(root/tag).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        pack=read(r,step)
        trajectory=deployment(r)
        for tag,mode in nets.items():
            points,coded=refine(trajectory,models[0],pack[1],mode)
            video_write(root/tag/(key(r)+'.mp4'),emit(method,pack,models[1],coded,points))
        if j%4==0: print('sealed',j,key(r),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del models,nets
    for tag in tags:
        print(tag+suffix);score(tag+suffix,probe)
if __name__=='__main__':run([t for t in sys.argv[1:]if not t.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

