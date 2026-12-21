"""Calibrate an updater only on generated history from training-pair rollouts.
Separate predictions and post-hoc quality references, report gate discrimination and rejected views.
"""
from pathlib import Path as P
import os,sys,json,time,math,numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from rgb_io import key,rows,length,sha
from emitted_guard import home,Steward,heatmaps,localize,utility
cache=P(os.environ['mc'])/'emitted_supervision'

def dataset(split,reader,dry):
    files=sorted(cache.glob(split+'_*.npz'))
    assert len(files)==(96 if split.startswith('fit')else 48)
    name=lambda f:f.stem[len(split)+1:]
    legal={key(r):r for r in rows(split.split('_')[0])}
    assert all(name(f)in legal and legal[name(f)]['split']=='train' for f in files)
    if dry:files=sorted(files,key=lambda f:length(legal[name(f)]),reverse=True)[:12]
    seq={k:[]for k in ['latent','labels','view','rotation']}
    starts=[]
    for f in files:
        with np.load(f)as z:
            n=len(z['labels'])
            starts.extend([len(starts)]*n)
            for k in seq:seq[k].append(z[k])
    x,y,v,r=[torch.from_numpy(np.concatenate(c)).cuda().float() for c in seq.values()]
    i=torch.as_tensor(starts,device='cuda')
    allix=torch.arange(len(x),device='cuda')
    b=torch.maximum(allix-1,i)
    masks=[]
    with torch.no_grad():
        for ids in allix.split(128):
            masks.append(localize(reader,x[ids],x[b[ids]],x[i[ids]]))
    m=torch.cat(masks)
    novel=torch.rad2deg(torch.arccos((v*v[i]).sum(1).clip(-1,1)))
    # Variant labels separate visible but damaged subjects from non-visible ones.
    q=y[:,0]
    hidden=(y[:,5]<.42)|(y[:,7]<128)
    clear=(q>=.82)&(y[:,5]>=.60)
    poor=(q<=.60)|hidden
    severe=(y[:,5]>=.60)&(y[:,7]>=128)&(q<=.60)
    turn=(novel>20.)
    t=torch.cat((y[:,[0,1,2,3,4,5,6,8]],(~poor)[:,None],clear[:,None]),1)
    bonuses=1.+1.20*severe.float()+1.45*(clear&turn).float()
    return dict(x=x,y=y,view=v,novel=novel,rot=r,start=i,prev=b,mask=m,idx=allix[allix!=i],weight=bonuses,
        turn=turn,hidden=hidden,bad=poor,clear=clear,severe=severe,t=t,files=[name(f)for f in files])

def fetch(data,k):
    return data['x'][k],data['x'][data['prev'][k]],data['x'][data['start'][k]],data['mask'][k]

@torch.no_grad()
def predict(model,data):
    model.eval()
    out=[]
    for k in torch.arange(len(data['x']),device='cuda').split(128):
        with torch.autocast('cuda',torch.bfloat16):
            a,v,b=model(*fetch(data,k))
        out.append(torch.cat([utility(a)[:,None],v,b.sigmoid(),a.sigmoid()],1))
    return torch.cat(out)

def thresholds(scores,data):
    idx=data['idx']
    clear=data['clear'][idx]
    rare=data['turn'][idx]&clear
    cov=data['mask'].sum((2,3))
    visible=cov[:,0]/cov[:,1].clamp_min(.001)
    def cut(s):
        v=torch.quantile(s[idx][clear],.08).item()
        if int(rare.sum())>=30:v=min(v,torch.quantile(s[idx][rare],.12).item())
        return v
    return dict(quality=cut(scores[:,0]),visible=cut(visible),strong=torch.quantile(scores[idx,0],.28).item())

def audit(pred,data,cut):
    f=lambda z:z.cpu().numpy()
    idx=f(data['idx'])
    clear=f(data['clear'])
    turn=f(data['turn'])
    true=f(data['y'][:,0])
    start=f(data['start'])
    masks=f(data['mask'].sum((2,3)))
    def auc(a):
        y=f(data['bad'])[idx]
        n=y.sum()
        return float((rankdata(-a[idx])[y].sum()-n*(n+1)/2)/max(n*(len(y)-n),1))
    p=f(pred)
    vals={}
    sel={'all':np.ones_like(turn,dtype=float),'visibility':masks[:,0]/np.maximum(.01,masks[:,1]),'trained':p[:,0]}
    sub={'damaged_visible':f(data['severe']),'poor':f(data['bad']),'obscured':f(data['hidden']),'clear':clear,
         'clear_turned':turn&clear,'clear_rotated':(f(data['rot'])>25)&clear,'blurred_visible':(f(data['y'][:,4])<.6)&(f(data['y'][:,5])>.60)&(f(data['y'][:,7])>=128)}
    for name,v in sel.items():
        reject=v<dict(all=.01,visibility=cut['visible'],trained=cut['quality'])[name]
        reject[start]=False
        rejectidx=reject[idx]
        def counts(c):
            ix=idx[c[idx]]
            return [int(reject[ix].sum()),len(ix),round(float(reject[ix].mean()),5)if len(ix)else None]
        # Quality of the most recent accepted history immediately BEFORE the next candidate.
        saved=np.maximum.accumulate(np.where(~reject,np.arange(len(v)),0))
        assert np.all(saved[idx-1]>=start[idx])
        hold=idx[rejectidx]
        reliable=true[saved[idx-1]]
        history=dict(mean=float(reliable.mean()),clear_rate=float(clear[saved[idx-1]].mean()),
            retained_when_skipping=float(true[saved[hold]].mean())if len(hold)else None,
            displaced_quality=float(true[hold].mean())if len(hold)else None)
        vals[name]=dict(auc=auc(v),rejected=int(rejectidx.sum()),counts={k:counts(z)for k,z in sub.items()},retained=history)
    return dict(count=len(idx),policy=vals)

def main():
    dry=sys.argv[1]=='probe'
    st=time.monotonic()
    torch.set_num_threads(1);torch.manual_seed(1516)
    reader=heatmaps()
    data=[dataset(n,reader,dry)for n in ['fit_4000','dev_4000','dev_3000']]
    fit=data[0]
    assert not(set(fit['files'])&set(data[1]['files']))
    net=Steward().to('cuda',memory_format=torch.channels_last).train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.019,fused=True)
    steps=16 if dry else 1250
    batch=88
    idx=fit['idx']
    for step in range(1,steps+1):
        opt.param_groups[0]['lr']=.0013*(.08+.92*math.cos(.5*math.pi*step/steps)**2)*min(1.,step/30)
        k=idx[torch.randint(len(idx),(batch,),device='cuda')]
        x,y,a,m=fetch(fit,k)
        # Corruption-free labels. Only small, common feature jitter for regularization.
        scale=1+torch.randn(batch,48,1,1,device='cuda')*.031
        with torch.autocast('cuda',torch.bfloat16):
            h,v,t=net(x*scale,y*scale,a*scale,m)
        b=fit['t'][k]
        err=F.binary_cross_entropy_with_logits(h,b,reduction='none')
        error=((err[:,:8].mean(1)+.40*err[:,8]+.42*err[:,9])*fit['weight'][k]).mean()
        profile=F.smooth_l1_loss(h[:,0].sigmoid(),b[:,0],beta=.06)
        d=((1.-(v*fit['view'][k]).sum(1))*b[:,5]).mean()
        tags=torch.stack([fit['turn'][k],fit['rot'][k]>25],1).float()
        loss=error+.67*profile+.16*d+.1*F.binary_cross_entropy_with_logits(t,tags)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.8);opt.step()
        if step%250==0 or step==steps:print('step',step,round(float(loss),4),round(time.monotonic()-st,2))
    vectors=[predict(net,d)for d in data]
    bounds=thresholds(vectors[0],fit)
    tag='emitted_guard'+('_probe' if dry else '')
    print(bounds)
    path=home/tag
    payload=dict(limits=bounds,trained=fit['files'],script=sha(P(__file__)),model=sha(P('emitted_guard.py')))
    torch.save(dict(weights=net.state_dict(),limits=bounds),path.with_suffix('.pt'))
    for name,d,pred in zip(['fit4000','dev4000','dev3000'],data,vectors):
        audit_result=audit(pred,d,bounds)
        print(name,audit_result['count'],{k:float(round(res['auc'],4)) for k,res in audit_result['policy'].items()})
        payload[name]=audit_result
        np.savez(home/(tag+'_'+name+'.npz'),scores=pred.cpu().numpy(),start=d['start'].cpu().numpy(),files=d['files'])
    path.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    print('memory_MiB',torch.cuda.max_memory_reserved()//2**20,'dur',round(time.monotonic()-st,2))
if __name__=='__main__':main()
