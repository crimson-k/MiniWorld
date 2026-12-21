"""A moving neural photographic surface read from an RGB observation.
The dev wrapper accepts outputs from the image-only foreground classifier and
causal tracker. Photometric fitting uses frame zero only. Tooling for full videos
has no access to annotation boxes until all candidate videos have been sealed.
"""
from moving_radiance import MovingRadiance,project
from grip_observer import rotation
from sealed_camera_stream import read
from render_lit_robot import restore as load_canvas
from clip_material_buffer import get
from sample_actor_view import rows,key,length,addr
from clip_material_buffer import root
from common import video_write
import numpy as np,torch,time,sys,json
import torch.nn.functional as F
def load(tag):
    d=torch.load(root/(tag+'.pt'),weights_only=False,map_location='cpu')
    assert set(d['keys'])==set(map(key,rows('fit')))
    m=MovingRadiance(n=d['points'],illum=d['mode']=='lit').cuda().eval()
    m.load_state_dict(d['model'])
    return m.requires_grad_(False)

def sensor(r,tag='filterInc'):
    z=root/'followPhoto_2100_pose'/(key(r)+'.npz')
    with np.load(z)as a:
        idx=torch.tensor([int(a['estimate'])],device='cuda')
        mat=torch.as_tensor(a['view'],device='cuda',dtype=torch.float).view(1,3,3)
        err=float(a['error'])
    pose=torch.from_numpy(np.load(root/tag/(key(r)+'.npy'))).cuda()
    return idx,mat,pose,err

def dpose(step,p,rot):
    shift=step[:,:3]*step.new_tensor([.00165,.00165,.0050])
    motion=rotation(step[:,3:]*.033,torch.eye(3,device=step.device))
    return p+shift,motion@rot
def frame_avg(x,w):
    return (x.mean(1,True)*w).sum((1,2,3))/w.sum((1,2,3)).clamp_min(8.)
def register(m,idx,p,basis,ref,origin,steps):
    # The registration loss has no term depending on a later image.
    t0=ref.permute(0,3,1,2).float()/255.
    target=t0[:,:3]
    vis=t0[:,3:4];mask=t0[:,4:5]
    eroded=-F.max_pool2d(-vis,3,1,1)
    w=(.48*vis+.52*eroded)
    B=6
    twist=p.new_zeros((B,6));twist[:,5]=p.new_tensor([0.,-1.4,1.4,0.,0.,0.])
    twist[3:5,0]=p.new_tensor([-1.5,1.5]);twist[:,1]=p.new_tensor([0.,0.,0.,.7,.7,-1.4])
    t=twist.requires_grad_()
    opt=torch.optim.Adam([t],lr=.29,fused=True)
    with torch.enable_grad():
        best=p.new_tensor([30.])
        saved=t[0].detach().clone()
        original=None
        for i in range(steps):
            opt.param_groups[0]['lr']=.27*(1.-i/steps)**1.25+.022
            opt.zero_grad(set_to_none=True)
            q,r=dpose(t,p,basis)
            a,alpha,_=m(idx.expand(B),q,r,origin)
            output=(a-target)
            value=frame_avg((output.square()+.0004).sqrt(),w*alpha.detach())
            shape=(alpha-mask).abs().sum((1,2,3))/mask.sum().clamp_min(16.)
            loss=5.*value+.74*shape+.0007*t.square().sum(1)
            loss.sum().backward()
            with torch.no_grad():
                if i==0:original=loss[0].detach()
                val,j=loss.min(0)
                saved=torch.where(val<best,twist.detach()[j],saved)
                best=torch.minimum(best,val)
                opt.step()
                t.clamp_(-4.5,4.5)
        return (*dpose(saved[None],p,basis),best,original)
def avg(x,d=5):return F.avg_pool2d(x,d,1,d//2,count_include_pad=False)
def combine(obs,base,layer,certainty,modes):
    c,a,z=layer
    mask=obs[:,3:4];full=obs[:,4:5]
    protect=1.-obs[:,11:12].clamp(0.,1.)
    valid=(a*mask*(.15+.85*protect)).clamp(0.,1.)
    # Ignore mismatched appearances, holes and unobserved surfaces.
    sim=frame_avg((avg(c)-avg(base)).abs(),valid)[:,None,None,None]
    score=((.22-sim)/.14).clamp(0.,1.)*certainty
    agree=(1.-(avg(base,7)-avg(c,7)).abs().mean(1,True)*2.9).clamp(.04,1.)
    control=.67*score+.33*agree*score
    z=(valid*control)
    detail=c-avg(c)
    delta=(c-base).clamp(-.5,.5)
    high=delta-avg(delta)
    result={}
    for style in modes:
        if style=='texture':val=base+z*(.78*high+.16*delta)
        elif style=='surface':val=base+z*.93*delta
        elif style=='edge':val=base+z*(.36*high+.48*delta)+.25*detail*z
        else:raise ValueError(style)
        result[style]=val
    return result
def estimate(m,packet,prior,model,modes,steps=42):
    y,pack=packet;idx,basis,path,err=prior
    p=path[:1,3:6]
    q,angle,quality,old=register(m,idx,p,basis,pack[3],pack[6],steps)
    confidence=((.99-quality)/.58).clamp(0.,1.)[:,None,None,None]
    track=path[:,6:15].view(-1,3,3)
    centers=path[:,:3]+(track@(q-p).unsqueeze(2)).squeeze(2)
    C=track@angle
    targets={k:[]for k in modes}
    with torch.no_grad():
        for part in torch.arange(len(y),device='cuda').split(16):
            obs,uv,ref,origin,*rest=get(pack,part,(0,))
            with torch.autocast('cuda',torch.bfloat16):
                base=model(obs[:,0],uv,ref,origin[:,0],rest[-1][:,0])[0]
            layer=m(idx.expand(len(part)),centers[part],C[part],origin[:,0])
            out=combine(obs[:,0],base,layer,confidence,modes)
            for k in modes:targets[k].append((out[k]-obs[:,0,:3]).permute(0,2,3,1))
        for k in modes:
            frames=y.permute(0,2,3,1).clone()
            frames[addr(pack[4].long())]+=torch.cat(targets[k])
            assert torch.isfinite(frames).all()
            targets[k]=frames.clamp(0.,1.).mul(255.).round().byte().cpu().numpy()
    return targets,[float(old),float(quality),float(confidence)]
def run(tag,types,probe,full):
    from score_closed_dev import area
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    m=load(tag)
    parent=load_canvas("litArmatlas_4200")
    torch.backends.cudnn.allow_tf32=True
    dev=sorted(rows('dev'),key=length,reverse=True)
    if full:
        from score_development_full import run as score
        assert len(dev)==48
    else:
        from score_closed_dev import run as score
        ids={(w["task"],w["episode"])for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
    suffix=('_dev48'if full else '')+('_probe'if probe else '')
    names={k:tag+'_surface_'+k+suffix for k in types}
    for name in names.values():(root/name).mkdir(exist_ok=False)
    start=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        packet=read(r,'4000')
        prior=sensor(r)
        end,metrics=estimate(m,packet,prior,parent,types)
        for ty,video in end.items():video_write(root/names[ty]/(key(r)+'.mp4'),video)
        print(key(r),np.round(metrics,4).tolist(),round(time.monotonic()-start,2),torch.cuda.max_memory_reserved()//1048576)
    del m,parent,packet,end
    for name in names.values():print('scoring',name);score(name,probe)
if __name__=='__main__':run(sys.argv[1],[k for k in sys.argv[2:]if not k.startswith('--')],'--probe'in sys.argv,'--full'in sys.argv)

