"""Fit dense initial-frame memory readers on MiniWorld C. Backbone and restorer stay frozen."""
from prepare_token_memory import root,train_index,rows,key,length,O
from token_surface import DenseSurface,output
from miniworld import train,sample
from miniworld.dreamtrue import attach,RENDER_CONDITION
from miniworld.object_memory import attach_memory,VERSION
import numpy as np,torch,os,sys,time,json,math
from pathlib import Path
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor

def teacher_model(step):
    launch=json.loads((O/(str(step)+'step/C/launch.json')).read_text())
    source=Path(launch['args'][launch['args'].index('--checkpoint')+1])
    rhs=json.loads((source.parent/'launch.json').read_text())
    sys.argv=['miniworld.train']+rhs['args']
    args=train.parse_args()
    dataset=train.build_dataset(args,randomize=True,color_aug=False)
    train.resolve_conditioning(args,dataset)
    os.environ['MW_EVAL_MMAP']='1'
    weights,meta=sample.read_checkpoint(str(source))
    assert meta['robotwin_input']==dataset.action_type=='robotwin_joint_commands_v2'
    assert meta['action_digest']==dataset.action_digest
    assert meta['render_condition']==RENDER_CONDITION and meta['object_memory']==VERSION
    model=train.build_denoiser(args).cuda()
    model.net.compact_time_conditioning=True
    model.net.use_checkpoint=False
    model.net.checkpoint_stride=1
    model.net.chunk_flash_attention=True
    attach(model.net,meta['dreamtrue'])
    attach_memory(model.net)
    sample.load_weights(weights,model)
    return model.eval().requires_grad_(False),str(source)

def data(probe):
    pool=sorted(train_index(),key=length,reverse=True)
    n=sum((length(r)+3)//4 for r in pool)
    # Include peak memory of the complete latent store in the pilot.
    lat=torch.zeros((n,144,15,20),dtype=torch.float16,device='cuda')
    target=torch.zeros((n,300,5),dtype=torch.float16,device='cuda')
    masks=torch.zeros((n*4,240,40),dtype=torch.uint8,device='cuda')
    offsets=[];spans=[]
    t=time.monotonic()
    def read(r):
        path=root/'token_fit'/(key(r)+'.npz')
        gt=root.parent/'causal_memory_20261216'/'gt'/(key(r)+'.npy')
        with np.load(path)as item:
            v=np.concatenate([np.load(gt),item['arm']],axis=1)
            return v,item['supervision'].reshape(-1,300,5),item['packed_mask']
    if probe:pool=pool[:8]
    p=0
    with ThreadPoolExecutor(2) as tp:
        q=[tp.submit(read,r) for r in pool[:3]]
        for i,r in enumerate(pool):
            v,y,mask=q.pop(0).result()
            if i+3<len(pool):q.append(tp.submit(read,pool[i+3]))
            k=len(v)
            assert k>=32 and len(mask)==length(r)==k*4-3
            offsets.append(p);spans.append(k-31)
            lat[p:p+k].copy_(torch.from_numpy(v));target[p:p+k].copy_(torch.from_numpy(y))
            masks[4*p:4*p+len(mask)].copy_(torch.from_numpy(mask))
            p+=k
    print('windows',len(pool),p,'time',round(time.monotonic()-t,2),'reserved MiB',torch.cuda.max_memory_reserved()//1048576)
    assert probe or n==p
    return lat,masks,target,np.array(offsets),np.array(spans),[key(r)for r in pool]
def batch(ds,rng,ids):
    z,m,t,p,w,_=ds
    initial=p[ids]
    offset=rng.integers(w[ids])
    j=torch.as_tensor(initial+offset,device='cuda')
    idx=j[:,None]+torch.arange(32,device='cuda')
    frames=(4*j)[:,None]+torch.arange(125,device='cuda')
    v=z[idx].float().transpose(1,2).contiguous()
    first=z[torch.as_tensor(initial,device='cuda'),:48,None].float()
    mask=m[frames][:,:,:,:,None]
    bits=torch.arange(7,-1,-1,device='cuda',dtype=torch.uint8)
    mask=((mask>>bits)&1).bool().reshape(len(ids),1,125,240,320)
    return first,v[:,:48].contiguous(),v[:,48:].contiguous(),mask,t[idx].float()
def supervision(net,labels,clean):
    valid=(1-clean.float())[:,:,None]
    fg,full,seen,u,v=labels.unbind(-1)
    overlap=valid*seen
    # Match the same visible physical surface, and withhold this term for currently occluded points.
    target=((u+.5)/16).long().clamp(0,19)+20*((v+.5)/16).long().clamp(0,14)
    losses=[]
    for sim,visibility in net.traces.values():
        nll=F.cross_entropy(sim.float().flatten(0,2),target.flatten(),reduction='none').view_as(target)
        match=(nll*overlap).sum()/overlap.sum().clamp_min(1.)
        wt=(.02+full)*valid
        bce=F.binary_cross_entropy_with_logits(visibility.float(),labels[:,:,:,:3],reduction='none').mean(-1)
        occ=(bce*wt).sum()/wt.sum().clamp_min(1.)
        losses.append(match+.7*occ)
    return sum(losses)/len(losses)
def loss_unit(model,adapter,inputs):
    first,gt,ctx,mask,labels=inputs
    mem=model.net.object_memory
    mem.prepare_training(first,gt,model.df_chunk_size,torch.zeros(len(gt),device='cuda'))
    model.net.vace.condition(ctx,mask)
    cond=gt.new_empty(len(gt),32,0)
    flow,y,t,clean=model(gt,cond,history_len=1,return_clean_mask=True)
    geo=supervision(adapter,labels,clean)
    w=labels[:,:,:,1]*(1-clean[:,:,None])
    delta=(y-gt).square().mean(1).flatten(2)
    image=(delta*w).sum()/w.sum().clamp_min(1)
    return flow,geo,image

def run(tag,num,objective,probe):
    import random
    random.seed(42501)
    np.random.seed(42501)
    torch.manual_seed(42501)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    rng=np.random.default_rng(3109)
    model,src=teacher_model(4000)
    adapter=DenseSurface(model.net).cuda().train()
    optim=torch.optim.AdamW(adapter.parameters(),lr=.00035,weight_decay=.008,fused=True)
    ds=data(probe)
    out=output/tag
    out.mkdir(exist_ok=False,parents=True)
    scale=None if probe else json.load(open(output/'depthpilot2'/'calibration.json'))
    if scale is not None:print('calibrated',scale)
    iters=2 if probe else num
    print('start',tag,'objective',objective,'layers',list(adapter.layers.keys()),'parameters',sum(p.numel()for p in adapter.parameters()))
    start=time.monotonic()
    cycle=[]
    vals=[]
    def norm(loss):
        params=list(adapter.parameters())
        g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return torch.stack([v.float().norm().square() for v in g if v is not None]).sum().sqrt().item()
    for it in range(1,iters+1):
        optim.zero_grad(set_to_none=True)
        optim.param_groups[0]['lr']=.00035*min(1.,(it+2)/10)*(.3+.7*(math.cos(it*math.pi/max(num,2))+1)*.5)
        batch_losses=[]
        for j in range(8):
            if not cycle:cycle=list(rng.permutation(len(ds[3])))
            ids=[cycle.pop()for _ in range(2)]
            inputs=batch(ds,rng,ids)
            with torch.autocast('cuda',torch.bfloat16):
                flow,geo,local=loss_unit(model,adapter,inputs)
            if probe and it==2 and j in (0,3,6):
                f,g,l=map(norm,(flow,geo,local))
                print('norms',f,g,l)
                assert f>0 and g>0 and l>0
                vals.append([.25*f/g,.18*f/l])
            loss=flow
            if objective!='plain':
                loss=loss+(scale['match']if scale else .0005)*geo
                if objective=='geometry_local':loss=loss+(scale['local']if scale else .05)*local
            (loss/8).backward()
            adapter.clear()
            model.net.object_memory.clear()
            batch_losses.append(torch.stack([flow.detach(),geo.detach(),local.detach()]))
        grads=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        val=torch.stack(batch_losses).mean(0).tolist()
        print('update',it,*[round(a,7)for a in val],'grad',round(grads.item(),7),'sec',round((time.monotonic()-start)/it,3),'peak',torch.cuda.max_memory_reserved()//1048576)
        if it==iters or not probe and it==num//2:
            with (out/(str(it)+'.pt')).open('xb')as fp:
                torch.save(dict(weights=adapter.state_dict(),keys=ds[-1],origin=src,step=it,scale=scale,objective=objective),fp)
    if probe:
        a,b=np.median(vals,0)
        with (out/'calibration.json').open('x')as f:json.dump(dict(match=a,local=b),f)
    print('finished',time.monotonic()-start)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3],'--probe'in sys.argv)

