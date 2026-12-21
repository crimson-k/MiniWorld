"""Learn which past surface samples really beat the currently visible one.
Training targets are computed from RGB and the visible foreground of training trajectories only.
"""
from learn_surfaces import get_data,split
from tile_choice import *
from rgb_io import rows,key,sha
from pathlib import Path as P
import numpy as np, time,math,os,sys,json
from copy import deepcopy

dest=P(os.environ['mem'])

def supervised(x,refs,target,mask,data,ordinal):
    cand,valid,approve,order,detail,edge=data
    b,r=cand.shape[:2]
    def distance(a,y):
        # Local perceptual discrepancy. Preserve relief and penalize displaced edges.
        pix=(a-y).abs().mean(1,True)
        a,b=power(a),power(y)
        dif=(a-b).abs().mean(1,True)
        texture=(pool(a.abs(),5)-pool(b.abs(),5)).abs().mean(1,True)
        return .74*pool(pix,7)+.32*pool(pix,3)+.82*pool(dif,7)+1.28*texture
    org=distance(x[:,:3],target)[:,None]
    tv=target[:,None].expand_as(cand).flatten(0,1)
    new=distance(cand.flatten(0,1),tv).unflatten(0,(b,r))
    scale=(org+new+.032)
    improvement=(org-new)/scale
    quality=(pool(sharp(cand.flatten(0,1)).abs(),5)-pool(sharp(tv).abs(),5)).unflatten(0,(b,r))
    edu=improvement-.025+torch.clamp(.65*quality,-.05,.05)
    label=torch.sigmoid(edu*17.)
    w=(mask[:,None]*valid).pow(.75)*(.22+3*edu.abs())
    wt=w.sum().clamp_min(1)
    def bern(p,y):return (F.binary_cross_entropy_with_logits(p,y,reduction='none')*w).sum()/wt
    def huber(p,y):return (F.smooth_l1_loss(p,y,reduction='none')*w).sum()/wt
    border=(morph(mask,5)-shrink(mask,5))[:,None]
    target_edge=torch.sigmoid((edu+.03)*22.)*(.66+.34*border)
    loss=bern(approve,label)+.64*huber(order,improvement*9)+.13*bern(detail,torch.sigmoid(-quality*66.))+.22*bern(edge,target_edge)
    if ordinal:
        support=.05+mask
        priority=(new.neg()/(org+.03)*6+valid.clamp_min(.001).log()*1.2).softmax(1)
        entropy=-(priority*F.log_softmax(order+valid.clamp_min(.001).log()*1.2,dim=1)).sum(1)
        loss=loss+.53*(entropy*support).sum()/support.sum()
    return loss

@torch.inference_mode()
def validate(module,data,probe):
    nums=[]
    for j in torch.arange(0,len(data),8,device='cuda').split(20):
        x,r,y,m=split(data,j)
        with torch.autocast('cuda',torch.bfloat16):cache=module(x,r)
        def measures(t):
            p=(y-t).abs().mean(1,True)
            a=power(t);b=power(y)
            h=(a-b).abs().mean(1,True)
            c=(pool(a.abs(),5)-pool(b.abs(),5)).abs().mean(1,True)
            return torch.stack([(u*m).sum()for u in (p,h,c)])
        vals=[x[:,:3]]+[blend(x,x[:,:3],cache,k) for k in ('dynamic','firstslot','strong')]
        nums.append(torch.cat([*(measures(z)for z in vals),m.sum().view(1)]))
        if probe:break
    total=torch.stack(nums).sum(0)
    return (total[:-1]/total[-1]).reshape(len(vals),3).cpu().numpy()

def train():
    torch.set_num_threads(1)
    torch.manual_seed(108)
    mode,phase,horizon=sys.argv[1:4]
    probe=phase=='probe'
    steps=int(horizon)
    root=dest/('tile_'+mode+('_probe'if probe else ''))
    data=get_data('fit',probe)
    dev=get_data('dev',probe)
    net=MaterialSelector().to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.003,fused=True)
    state=lambda model:list(model.parameters())+[x for x in model.buffers()if x.dtype==torch.float32]
    a,b=state(net),state(ema)
    t=time.monotonic()
    audit=dict(training=list(map(key,rows('fit'))),dev=list(map(key,rows('dev'))),visible=sha(dest/'silhouette.pt'),log=[])
    assert not (set(audit['training'])&set(audit['dev']))
    best=-1.e5
    for i in range(1,(5 if probe else steps)+1):
        opt.zero_grad(set_to_none=True)
        j=torch.randint(len(data),(24,),device='cuda')
        x,r,y,m=split(data,j)
        opt.param_groups[0]['lr']=.0004*min(1,i/80)*(.09+.91*(.5+.5*math.cos(math.pi*i/steps)))
        with torch.autocast('cuda',torch.bfloat16):cache=net(x,r)
        cost=supervised(x,r,y,m,cache,mode=='order')
        cost.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(b,a,max(.014,2/(i+2)))
        if i in (120,steps)or i%500==0 or probe and i==5:
            z=validate(ema,dev,probe)
            score=-float((z[1]*[1.,.84,.92]+z[3]*[.75,.54,.68]).sum())
            audit['log'].append(dict(step=i,loss=cost.item(),metrics=z.tolist(),score=score))
            print(i,round(time.monotonic()-t,2),round(cost.item(),4),z.round(5).tolist())
            if score>best:
                best=score
                audit['best']=i
                torch.save(dict(net=ema.state_dict(),mode=mode,step=i,version='visibility_rank_1'),root.with_suffix('.writing'))
                root.with_suffix('.writing').replace(root.with_suffix('.pt'))
            root.with_suffix('.json').write_text(json.dumps(audit,indent=2))
    print('peak',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':train()
