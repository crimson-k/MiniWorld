"""Teach the memory lookup on forecasts already containing errors, from training trajectories only.
No label or target enters the model's image, orientation, reliability, or candidate features.
"""
from material_advisor import *
from rgb_io import key,rows,sha
from fit_emitted_guard import dataset,predict
import numpy as np
from copy import deepcopy
from pathlib import Path
import time,math,sys
cache=Path(os.environ['mc'])
def samples(name,reader,guard,dry):
    split=name.split('_')[0]
    pack=dataset(name,reader,dry)
    ns=pack['files']
    assert set(ns)<=set(key(r)for r in rows(split)if r['split']=='train')
    pack['pred']=predict(guard,pack)
    n=len(pack['x'])
    t=torch.arange(n,device='cuda')
    start=pack['start']
    indices=select(pack['pred'],start,t)
    assert torch.all(indices[t!=start]<t[t!=start,None])
    pack['refs']=indices
    pack['different']=unique(indices)
    # Paired target for the supervised loss only. It is loaded AFTER all input keys.
    ref=[np.load(cache/'gt'/(k+'.npy'),allow_pickle=False) for k in ns]
    y=torch.from_numpy(np.concatenate(ref)).cuda().float()
    assert y.shape==pack['x'].shape
    pack['target']=y
    # Rank prior memories by clear visible surface and angular agreement. Camera
    # direction is available only here in the training fit and offline diagnostic.
    reliability=pack['y'][:,0][indices]
    anchor=indices==start[:,None]
    reliability=torch.where(anchor,(reliability*.12+.88),reliability)
    orientation=(pack['view'][:,None]*pack['view'][indices]).sum(2).clamp(-1,1)
    # A visible earlier face outranks an occluded face even if the latter is recent.
    usefulness=(.22+.78*torch.exp(-6*(1.-orientation)))*reliability
    pack['utility']=usefulness.masked_fill(~pack['different'],-1.)
    return pack
def take(d,i):
    z=d['x'];score=d['pred'];m=d['mask']
    ix=d['refs'][i]
    return z[i],m[i],score[i],z[ix],m[ix],score[ix],d['different'][i]
def objective(out,d,i):
    delta,logits=out
    applied=d['x'][i]+delta
    residual=applied-d['target'][i]
    mask=d['mask'][i]
    area=visible(mask)
    n=area.flatten(1).sum(1).clamp_min(3.)
    high=residual-F.avg_pool2d(residual,3,1,1,count_include_pad=False)
    def reduce(y):
        return (area*y.mean(1,True)).flatten(1).sum(1)/n
    support=(reduce(residual.square())+1e-4).sqrt()+.6*reduce((high.square()+.005**2).sqrt())
    # A soft rank supervises selection among older groups, not only local repair.
    optimum=d['utility'][i]
    attention_loss=-(torch.softmax(optimum*9,1)*torch.log_softmax(logits,1)).sum(1)
    return (support*(1+.38*d['severe'][i].float())+.075*attention_loss).mean()
@torch.inference_mode()
def evaluate(net,d):
    vals=[]
    for i in d['idx'].split(58):
        data=take(d,i)
        x,mask=data[:2];y=d['target'][i]
        with torch.autocast('cuda',torch.bfloat16):
            q,rank=net(*data)
            fixed,_=net(*data,mode='first')
        ref=d['utility'][i]
        selected=ref.gather(1,rank.argmax(1,keepdim=True))
        min4=ref.max(1,keepdim=True).values
        pref=torch.where(ref[:,1]>0,ref[:,1],ref[:,0])[:,None]
        def metric(z):
            return (visible(mask)*(x+z-y).square().mean(1,True)).flatten(1).sum(1,keepdim=True)
        vals.append(torch.cat([metric(0),metric(q),metric(fixed),selected,pref,ref[:,:1],min4],1))
    a=torch.cat(vals)
    def run(sel):
        if not sel.any():return {}
        r=a[sel]
        return dict(n=len(r),retrieval=[round(k,5)for k in r[:,3:].mean(0).tolist()],
                    rel_mse=[round(k,5)for k in (r[:,1:3].sum(0)/r[:,0].sum()).tolist()],
                    win_ratio=round(float((r[:,1]<r[:,2]).float().mean()),4))
    i=d['idx']
    return dict(all=run(i>=0),damaged=run(d['bad'][i]),novel=run(d['turn'][i]&d['clear'][i]))
def main(phase):
    dry=phase=='probe'
    st=time.monotonic()
    torch.manual_seed(934);torch.set_num_threads(1)
    reader=heatmaps();guard,_=load_steward()
    train=samples('fit_4000',reader,guard,dry)
    dev=samples('dev_4000',reader,guard,dry)
    assert not(set(train['files'])&set(dev['files']))
    print('pairs',len(train['idx']),len(dev['idx']),round(time.monotonic()-st,1))
    model=ReadableMaterial().to('cuda',memory_format=torch.channels_last)
    avg=deepcopy(model).requires_grad_(False).eval()
    opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.018,fused=True)
    steps=10 if dry else 1100
    original=list(model.parameters());smooth=list(avg.parameters())
    curve=[]
    for step in range(1,steps+1):
        k=train['idx'][torch.randint(len(train['idx']),(40,),device='cuda')]
        features=take(train,k)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0006*min(1.,step/60)*(.14+.86*math.cos(.5*math.pi*step/steps)**2)
        with torch.autocast('cuda',torch.bfloat16):
            out=model(*features,mode='first' if step%9==0 else 'all')
        loss=objective(out,train,k)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.2,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(smooth,original,max(.018,2./(step+2)))
        if step%200==0 or step==steps:
            print('fit',step,round(loss.item(),5),round(time.monotonic()-st,2))
            curve.append([step,loss.item()])
    result=evaluate(avg,dev)
    print('dev',result)
    prefix=home/('material_advisor_probe'if dry else 'material_advisor')
    if prefix.with_suffix('.pt').exists():raise FileExistsError(prefix)
    torch.save(dict(net=avg.state_dict(),method='causal_reader_v1',step=steps),prefix.with_suffix('.pt'))
    with prefix.with_suffix('.json').open('x')as f:
        json.dump(dict(result=result,fit=train['files'],dev=dev['files'],source=sha(Path('material_advisor.py')),
           learn=sha(Path(__file__)),curve=curve,elapsed=time.monotonic()-st),f,indent=2)
    print('peak_MiB',torch.cuda.max_memory_reserved()//2**20,'seconds',round(time.monotonic()-st,1))
if __name__=='__main__':main(sys.argv[1])
