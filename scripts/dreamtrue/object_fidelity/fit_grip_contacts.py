"""Learn near-finger response with contact as an auxiliary target, never as input."""
from grip_contact_motion import *
from fit_grip_observer import prepare,angle,discrepancy
from moving_prior_inputs import fit_observations
from surface_patches import root
from prepare_surface_labels import root as catalogue
from common import read_rows,key,D
from motion_partitions import split
import numpy as np,sys,time,copy
def load(probe):
    fbody=FingerField().cuda().eval()
    (_,p,pads,_,_),y,seq,keys=prepare(probe)
    a,code,basis,_=fit_observations(((seq[:,1],),y,keys))
    rows={key(r):r for r in read_rows('fit')}
    N=seq[-1].sum().item()
    contacts=torch.empty(N,2,3,device='cuda')
    geom=torch.empty(N,4,28,device='cuda')
    actual=torch.empty(N,16,device='cuda')
    for j,(k,(b,n))in enumerate(zip(keys,seq.tolist())):
        sample=slice(b,b+n)
        with np.load(catalogue/'grip_fit'/(k+'.npz'))as v:
            assert int(v['fold'])==split(rows[k])
            actual[sample].copy_(torch.from_numpy(v['pose']))
        layer=fbody(pads[sample][None],a[sample][None],code[j:j+1],basis[j:j+1])
        geom[sample]=layer[0]
        with np.load(D/rows[k]['reward'])as d:
            c=np.stack([d[w][:n,0]>0 for w in ('gripper_contact_count','bilateral_contact','gripper_holds')],-1)
        contacts[sample].copy_(torch.from_numpy(c))
    assert len(a)==len(geom) and torch.isfinite(geom).all()
    return (p,a,actual,pads,geom),y,seq,contacts,keys
def sample(batch,span,ds):
    parts,y,seq,sensors,keys=ds
    u=torch.randint(len(seq),(batch,),device='cuda')
    start,n=seq[u].T
    k=(torch.rand(batch,device='cuda')*(n-span+1).clamp_min(0)).long()
    k=(torch.rand_like(k.float())>.34).long()*k
    e=k[:,None]+torch.arange(span,device='cuda')
    j=start[:,None]+torch.minimum(e,n[:,None]-1)
    args=[a[j] for a in parts]
    return (*args,k==0),y[j],y[start,:3],e<n[:,None],sensors[j]
def objective(model,batch):
    args,y,o,valid,truth=batch
    with torch.autocast('cuda',torch.bfloat16):pred,st,contact=model(args)
    P,R,Q,uncertain=pred
    D,k,logits,retention,body,rot,A,d=st
    com=y[...,:3];lab=y[...,3:].unflatten(-1,(3,3))
    old=prev(com)
    rottrue=lab@prev(lab).transpose(-1,-2)
    # Supervision under all rigid hypotheses is computed in metres.
    residual=(A@old[:,:,None,:,None]).squeeze(-1)+d-com[:,:,None]
    label=residual.norm(dim=-1)+.033*angle(A-rottrue[:,:,None])
    prior=(-torch.log1p(label*2400.)*3.).softmax(-1)
    moving=((com-old).norm(dim=-1)+.033*angle(rottrue-model.I))>.0009
    w=valid.float()*(.42+1.7*moving.float()+.44*((com-o[:,None]).norm(dim=-1)>.018))
    w[:,0]=0.
    avg=lambda z:(z*w).sum()/w.sum().clamp_min(1.)
    base=((Q[:,0]-o).norm(dim=-1)*500.).log1p().mean()
    # Supervise a material point anchored to the estimated initial observation.
    mark=com+(lab@(Q.detach()-o[:,None]).unsqueeze(-1)).squeeze(-1)
    motion=avg(discrepancy(P,mark,R,lab))
    anchor=avg(discrepancy(body,mark,rot,lab))
    update=(D@prev(mark)[...,None]).squeeze(-1)+k-mark
    vel=avg((update.norm(dim=-1)*2800.).log1p()+.66*(angle(rottrue-D)*96.).log1p())
    ce=avg(-(prior*logits.log_softmax(-1)).sum(-1))
    # Summarize trajectory reliability without observing physical contact at deployment.
    dist=(project(P)-project(mark)).norm(dim=-1)
    turn=angle(R-lab)
    tag=torch.stack([dist<2.,turn<.087266],2).float()
    confidence=avg(F.binary_cross_entropy_with_logits(uncertain,tag,reduction='none').mean(-1))
    slip=(P-prev(P))-(mark-prev(mark))
    agreement=avg((slip.norm(dim=-1)*830.).log1p()+.57*(angle((R-prev(R))-(lab-prev(lab)))*62.).log1p())
    total=motion+.31*anchor+.19*base+.45*vel+.18*ce+.16*confidence+.54*agreement
    binary=F.binary_cross_entropy_with_logits(contact,truth,reduction="none",pos_weight=y.new_tensor([1.5,2.,2.]))
    contact_loss=avg(binary.mean((2,3)))
    if model.mode!="mute":total=total+.45*contact_loss
    return total,[motion,anchor,vel,ce,agreement,avg((dist<2.).float()),avg((turn<.0873).float()),avg(retention[:,:,0]),contact_loss]
def run(tag,mode,steps,batch,span,probe):
    torch.set_num_threads(1);torch.manual_seed(71615)
    torch.set_float32_matmul_precision('highest')
    model=ContactKalman(mode).cuda()
    avg=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),.00036,weight_decay=.002,fused=True)
    ds=load(probe);t=time.monotonic()
    for i in range(1,steps+1):
        scale=min(1.,(i+5)/100.)*(.555+.445*math.cos(math.pi*i/steps))
        opt.param_groups[0]['lr']=.00046*scale
        opt.zero_grad(set_to_none=True)
        loss,items=objective(model,sample(batch,span,ds))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(avg.parameters()),list(model.parameters()),max(.017,2./(i+2.)))
        if i in (1,10,steps)or i%500==0:
            print('step',i,'objective',round(float(loss.detach()),4),[round(float(z.detach()),4)for z in items],round((time.monotonic()-t)/i,5),torch.cuda.max_memory_reserved()//1048576)
        if i in (steps//2,steps)and (not probe or i==steps):
            with (root/(tag+'_'+str(i)+'.pt')).open('xb')as f:torch.save(dict(mode=mode,model=avg.state_dict(),keys=ds[-1],step=i),f)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]),'--probe'in sys.argv)

