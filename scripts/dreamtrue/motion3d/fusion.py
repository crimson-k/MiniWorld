"""Train-split probe only. Reacquire 3-D point tracks inside appearance-verified support."""
import torch
import torch.nn.functional as F
from calibrated2 import estimate,grid,sample,unproject
from track_full import track

def reference_queries(orig,masks,robot,rgb):
    # There are no simulation seeds. Use up to five anchor frames for each subject.
    with torch.no_grad():
        t,c,h,w=rgb.shape
        positions=orig['uv'];ok=orig['ok']
        p=grid(h,w,rgb)
        dark=rgb.amax(1)*.65+rgb.mean(1)*.35<.42
        seeds=[]
        for k in range(3):
            if k==0:
                support=(masks[:,0]>.42)&(masks[:,1]>.35)&(robot==0)
                near=(p-positions[:,0,None,None]).norm(dim=-1)<46.
                support=support&near
            else:
                shift=orig['hand'][k-1]['shift']
                geom=sample(robot[:,None],p[None]-shift[:,None,None])[...,0]
                dist=(p-positions[:,k,None,None]).norm(dim=-1)
                support=dark&(geom>0)&(dist<32.)
            # Select spatially spread points including the central region; skip anchors with no evidence.
            frames=torch.where(ok[:,k]&(support.sum((-2,-1))>=8))[0]
            if len(frames)==0:continue
            frames=frames[torch.linspace(0,len(frames)-1,min(len(frames),5),device=p.device).round().long()]
            for t0 in frames:
                cand=p[support[t0]]
                center=positions[t0,k]
                nearest=(-(cand-center).square().sum(1)).argmax()
                used=[]
                dmin=torch.full_like(cand[:,0],1e8)
                for _ in range(7):
                    xy=cand[nearest]
                    used.append(xy)
                    dmin=torch.minimum(dmin,(cand-xy).square().sum(1))
                    nearest=dmin.argmax()
                xy=torch.stack(used)
                seeds.append(torch.cat([t0.expand(len(xy),1),xy,xy.new_full((len(xy),1),k)],dim=1))
        return torch.cat(seeds).contiguous() if seeds else positions.new_empty(0,4)

def combine(result,observed,seeds,m,K):
    coord=observed['uv'];depth=observed['z']
    steps,subjects=depth.shape
    if not len(seeds):
        return dict(uv=coord,z=depth,p=unproject(coord,depth,K),ok=observed['ok'],support=depth*0)
    _,points,visibility,conf=result
    # TrackRefiner uses image-plane coordinates plus relative depth. Each point is calibrated
    # at its own visible query frame. Subtracting its offset preserves the subject reference.
    ix=seeds[:,0].long();ids=seeds[:,-1].long();q=torch.arange(len(ix),device=ix.device)
    pos3=torch.cat([coord,depth[...,None]],-1)
    z=points[...,2]*observed['scale'][:,None]
    uvz=torch.cat([points[...,:2],z[...,None]],-1)
    shifted=uvz-uvz[ix,q][None]+pos3[ix,ids][None]
    dd=(shifted-pos3[:,ids]).detach()
    delta=(dd[...,:2]/3.).square().sum(-1)+(dd[...,2]/.018).square()
    see=sample(m[:,:1],points[...,:2].detach())[...,0]>.15
    good=(visibility>.5)&(conf>.2)&((ids!=0)|see)&(delta<15)
    weight=(good*conf.clamp(0.,1.)/((1.+delta)*(1.+(torch.arange(steps,device=q.device)[:,None]-ix).abs()/8.))).detach()
    weighted=F.one_hot(ids,3).to(weight)[None]*weight[...,None]
    support=weighted.sum(1)
    # Robust 3-D fusion. Limit the influence of highly correlated point tracks.
    match=torch.einsum('tks,tki->tsi',weighted,shifted)/support.clamp_min(1.e-6)[...,None]
    alpha=support/(5.+support)
    fused=pos3+(match-pos3)*alpha[...,None]
    return dict(uv=fused[...,:2],z=fused[...,2],p=unproject(fused[...,:2],fused[...,2],K),ok=observed['ok'],support=support,alpha=alpha)

def infer(net,rgb,z,mesh,m,K,E,xf,do_track=True):
    obs=estimate(rgb,z,mesh,m,K,E,xf)
    q=reference_queries(obs,m.detach(),mesh,rgb.detach())
    if not do_track:q=q[:0]
    pts=track(net,rgb,z,K,q[:,:3].contiguous()) if len(q)>0 else None
    out=combine(pts,obs,q,m,K)
    out['seeds']=q
    out['active']=obs
    return out
