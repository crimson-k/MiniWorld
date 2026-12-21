"""Test-time appearance calibration from a single allowed first observation.
Each call starts from the same frozen material field. No image after frame zero
participates in an adaptation step. Only the selected feature grid is adjusted.
"""
import copy,json,time,sys
from torch.nn import functional as F
from render_calibrated_view import *
from emit_volume_candidates import write
from common import video_write
from score_closed_dev import run as score,area
def initial_view(prior,r,ref,top):
    pred=root/'followPhoto_2100_pose'/(key(r)+'.npz')
    with np.load(pred)as inp:
        pose=torch.from_numpy(inp["prior"][:1]).cuda()
        basis=torch.tensor(inp["view"],device='cuda')[None]
        idx=torch.tensor([int(inp['estimate'])],device='cuda').long()
    return pose[:,3:6],basis,idx
def mean(z,w):return (z*w).sum()/w.expand_as(z).sum().clamp_min(.01)
def adapt(net,prior,ref,top,start,rot,source,iters):
    with torch.no_grad():
        pix=coordinate(128,128,ref.device)[None]+top[:,None].float()
        x=prior.render(source,start,rot,pix,64).view(1,128,128,5)
        coarse=unpack(pack(chw(x)))
        grid=pix.transpose(1,2).reshape(1,2,128,128)
        target=ref.clone()[:,:3]
        visible=ref.clone()[:,3:4]
        mask=ref.clone()[:,4:5]
        interior=-F.max_pool2d(-visible,3,1,1)
        use=visible*.32+.68*interior
        weight=F.max_pool2d(mask,7,1,3)+.003
        small=copy.deepcopy(net)
        small.requires_grad_(False)
        template=small.lookup[source].clone()
        small.lookup=nn.Parameter(template.clone())
        small.tint=nn.Embedding.from_pretrained(small.tint.weight[source].clone(),freeze=True)
        small.limit=small.limit[source].clone()
    if not iters:return small
    opt=torch.optim.AdamW([small.lookup],lr=.025,weight_decay=0.,fused=True)
    for i in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',torch.bfloat16):
            rgb,seg,v=small(coarse,grid,torch.zeros_like(source),start,rot)
        recon=mean(((rgb-target).square()+.00004).sqrt(),use)
        shape=mean(F.binary_cross_entropy_with_logits(seg,mask,reduction='none'),weight)
        loss=6.*recon+.85*shape+.34*(small.lookup-template).abs().mean()
        if i==0:old=float(recon.detach())
        if i==int(iters*.70):opt.param_groups[0]['lr']*=.23
        loss.backward();opt.step()
    print('t0',float('%.4f'%old),float('%.4f'%float(recon.detach())))
    return small.eval().requires_grad_(False)
@torch.no_grad()
def show(prior,small,p,orig,idx,rot):
    ans=[]
    for i in torch.arange(len(p),device=p.device).split(16):
        q=preview(prior,p[i],orig[i],(idx[i],rot[i],None),128)
        camera=coordinate(128,128,p.device).T[None].reshape(1,2,128,128)+orig[i,:,None,None]
        t,_,r=location(p[i])
        angles=r@rot[i]
        with torch.autocast('cuda',torch.bfloat16):
            c,m,u=small(unpack(pack(q)),camera,torch.zeros_like(idx[i]),t,angles)
        ans.append(cat(c,m.sigmoid(),u.exp(),q))
    return torch.cat(ans)
@torch.no_grad()
def blend(raw,projected,state,mode):
    y,s,uv,origin,pose,ref,top=raw
    x=s.float()/255.
    data=hwc(projected)
    rgb,alpha,err,coarse,prior_a,z=data.split([3,1,1,3,1,1],-1)
    z=z/prior_a.clamp_min(.04)
    subject=x[...,3:4]
    objectness=x[...,4:5]
    zarm=(x[...,12:13]+x[...,13:14]*256.)*255./32768.
    visible=1.-x[...,11:12]*torch.sigmoid((z-zarm+.008)*260.)
    def avg(x,k):
        return hwc(F.avg_pool2d(chw(x),k,1,k//2,count_include_pad=False))
    def local(x,k=7):
        return avg(x*alpha,k)/avg(alpha,k).clamp_min(.03)
    src=hwc(crop(y,origin))
    overlap=(alpha*objectness).sum((1,2,3))*2./(alpha+objectness).sum((1,2,3)).clamp_min(1.)
    trust=(1.-(state-.16)/.25)
    geometry=((overlap[:,None,None,None]-.54)/.35).clamp(0.,1.)
    support=subject*visible*geometry*alpha*max(0.,min(1.,trust))
    photo=local((rgb-src).abs().mean(-1,True))
    cert=torch.exp(-12.*photo)*(.45+.55*torch.exp(-4.*err))
    if mode=='direct':return write(.68*support*cert,origin,y,rgb)
    elif mode=='detail':
        detail=(rgb-local(rgb))-.32*(src-local(src))
        return write(.82*support*cert,origin,y,src+detail.clamp(-.24,.24))
    else:raise ValueError(mode)
def run(tag,iters,action,probe):
    torch.set_num_threads(1);torch.set_float32_matmul_precision("highest")
    prior=VisualPrior("softPhotos");net=load_light('sceneLight_10000')
    suffix='_probe2' if probe else ''
    dev=sorted(rows('dev'),key=length,reverse=True)
    if action=='diagnostic':
        folder=root/(tag+'_look'+suffix)
        folder.mkdir(exist_ok=False);models=reader()
    else:
        assert action=='full'
        ids={(w["task"],w["episode"]) for w in json.loads((area/'development_inputs.json').read_text())}
        dev=[r for r in dev if (r["task"],r["source_episode_index"])in ids]
        assert len(dev)==8
        models=base_model(),suite()
        names={kind:tag+'_'+kind+suffix for kind in ('direct','detail')}
        for name in names.values():(root/name).mkdir(exist_ok=False)
    t=time.monotonic()
    for j,r in enumerate(dev[:1 if probe else len(dev)]):
        if action=='full':
            with np.load(S/'native_dev_4000'/'raw'/(key(r)+'.npz'))as f:
                assert f['task']==r['task'] and f['episode']==r['source_episode_index']
                bgr=f['bgr']
            torch.set_float32_matmul_precision("high")
            raw=deploy(*models,r,bgr)
            torch.set_float32_matmul_precision("highest")
            ref,top=raw[-2:];orig=raw[3]
        else:
            ref,top=anchor(models,batchval(read_video(D/r['video'],[0])),batchval(robot(r,[0])))
        model=adapt(net,prior,ref.clone(),top.clone(),*initial_view(prior,r,ref,top),iters)
        p,idx,basis,err=packet(r,'combined')
        if action=='diagnostic':
            p,idx,basis=p[::4],idx[::4],basis[::4]
            orig=logical_crop(p)
        f=show(prior,model,p,orig.float(),idx,basis)
        if action=='full':
            for kind,name in names.items():
                video_write(root/name/(key(r)+'.mp4'),blend(raw,f,err,kind))
        else:
            with (folder/(key(r)+'.npz')).open('xb')as dst:
                np.savez(dst,origin=orig.cpu().numpy(),field=byte(f).cpu().numpy(),error=err)
        print('sealed',key(r),round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    if action=='full':
        del models,prior,net,model
        for name in names.values():score(name,probe)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3],'--probe'in sys.argv)

