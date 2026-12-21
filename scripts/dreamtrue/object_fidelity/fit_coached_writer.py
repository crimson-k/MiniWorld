"""Fit a read-side causal error estimate to previous model output. Never a sampler.
Only the training function opens GT. Effects on rendered videos require a separate WorldArena run.
"""
from pathlib import Path as P
import os,sys,math,time,json,numpy as np
import torch
import torch.nn.functional as F
from rgb_io import rows,key,sha
from profile_history_writer import read_base,p,cache,clip
from coached_writer import aggregate,Writer

@torch.no_grad()
def training_pairs(net,split,dry):
    name=split+'_4000'
    with np.load(p/('emitted_guard_'+split+'4000.npz'),allow_pickle=False)as a:
        allowed=set(key(r)for r in rows(split)if r['split']=='train')
        ids=a['files'].tolist()
        assert set(ids)<=allowed and len(ids)==(96 if split=='fit'else 48)
        forecasts=dict(zip(ids,np.split(a['scores'],np.unique(a['start'])[1:])))
    if dry:ids=sorted(ids,key=lambda k:-(cache/'gt'/(k+'.npy')).stat().st_size)[:4]
    features=[];results=[];quality=[];before=[];counts=[]
    for i,k in enumerate(ids):
        with np.load(cache/'emitted_supervision'/(name+'_'+k+'.npz'))as d:
            emitted=torch.tensor(d['latent'],dtype=torch.float32)
            label=torch.tensor(d['labels'][:,0],dtype=torch.float32)
        prediction=torch.tensor(forecasts[k],dtype=torch.float32)
        # Targets derived from the observed training clip at the *same* past time.
        # GT code and labels are used only below for loss construction and diagnostics.
        ref=torch.tensor(np.load(cache/'gt'/(k+'.npy')),dtype=torch.float32)
        assert emitted.shape==ref.shape and len(ref)==len(prediction)
        current=teacher=net._seed(clip(emitted[:1]))
        prior=None
        for t in range(0,len(emitted),2):
            now=emitted[t:t+2]
            raw=net._advance(current,clip(now))
            feat,prior,_=aggregate(current,raw,now,prediction[t:t+2],prior)
            current=raw
            # Construct the teacher only after consuming the emitted-only features.
            teacher=net._advance(teacher,clip(ref[t:t+2]))
            features.append(feat)
            results.append(teacher[0,16:]-current[0,16:])
            quality.append(label[t:t+2].mean())
            before.append(current[0])
            counts.append(i)
        if i%24==23:print('prepared',split,i+1,len(features),flush=True)
    return dict(x=torch.stack(features),y=torch.stack(results),q=torch.stack(quality),
                old=torch.stack(before),vids=ids,index=torch.tensor(counts))

def projections(net):
    # Value and key directions of actual frozen readers are held fixed during regression.
    # Include the value-to-output map, so channels important to the denoiser dominate.
    g=torch.zeros(128,128)
    for layer in net.readers.values():
        v=layer.kv.weight[128:]
        k=layer.kv.weight[:128]
        mat=layer.out.weight@v
        def unit(H):
            q=H.T@H
            return q/(q.trace()/128).clamp_min(1e-8)
        g+=.8*unit(mat)+.2*unit(k)
    return g/len(net.readers)
def projected_err(delta,geo):
    return ((delta@geo)*delta).mean((1,2))
@torch.no_grad()
def compare(net,model,geo,d):
    model.eval()
    values=[]
    for ix in torch.arange(len(d['x'])).split(128):
        x=d['x'][ix]
        y=d['y'][ix]
        delta=model(x)
        actual=d['old'][ix]
        corrected=actual.clone();corrected[:,16:]+=delta
        goal=actual.clone();goal[:,16:]+=y
        def readerr(trial):
            samples=[]
            for reader in net.readers.values():
                query=actual.new_zeros(len(actual),1,reader.out.weight.shape[0])
                z=reader(query,goal)
                v=reader(query,trial)
                samples.append((z-v).square().mean((1,2)).sqrt()/z.square().mean((1,2)).sqrt().clamp_min(1e-6))
            return torch.stack(samples).mean(0)
        e=torch.stack([y.square().mean((1,2)).sqrt(),(y-delta).square().mean((1,2)).sqrt(),
           projected_err(y,geo).sqrt(),projected_err(y-delta,geo).sqrt(),readerr(actual),readerr(corrected),
           delta.square().mean((1,2)).sqrt()],1)
        values.append(e)
    result=torch.cat(values)
    ans={}
    for name,sel in {'all':d['q']>=0,'clear':d['q']>=.82,'fault':d['q']<=.6}.items():
        if not torch.any(sel):continue
        r=result[sel]
        ans[name]=dict(count=len(r),means=r.mean(0).tolist(),fraction_better=float((r[:,5]<r[:,4]).float().mean()))
        print(name,len(r),r.mean(0).numpy().round(5),round(ans[name]['fraction_better'],4))
    return ans
def main(stage):
    dry=stage=='probe'
    torch.set_num_threads(1);torch.manual_seed(973)
    start=time.monotonic()
    net=read_base()
    geo=projections(net)
    use=training_pairs(net,'fit',dry)
    dev=training_pairs(net,'dev',dry)
    assert not set(use['vids'])&set(dev['vids'])
    dim=use['x'].shape[1]
    model=Writer(dim)
    model.mu.copy_(use['x'].mean(0))
    model.sigma.copy_(use['x'].std(0).clamp_min(.003))
    model.base.copy_(use['y'].mean(0))
    optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.025)
    steps=10 if dry else 680
    for s in range(steps):
        model.train()
        i=torch.randint(len(use['x']),(112,))
        x=use['x'][i];y=use['y'][i];q=use['q'][i]
        error=model(x+.018*torch.randn_like(x)*model.sigma)-y
        compound=.5*error.square().mean((1,2))+.5*projected_err(error,geo)
        loss=(compound*(1+.66*(q<.6).float())).mean()*1.e3
        optim.param_groups[0]['lr']=.0015*(.11+.89*math.cos(math.pi*.5*s/steps)**2)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        if (s+1)%200==0:print('step',s+1,float(loss))
    tag='coached_writer'+('_probe'if dry else '')
    path=p/(tag+'.pt')
    assert not path.is_file()
    torch.save(dict(dim=dim,writer=model.state_dict()),path)
    report=dict(fit=use['vids'],dev=dev['vids'],checkpoint=sha(path),steps=steps,
        columns=['RMS','RMS after','value error','value after','zero-query relative error','after','update strength'])
    for d,k in [(use,'train'),(dev,'development')]:
        print(k,'clips',len(d['vids']));report[k]=compare(net,model,geo,d)
    dest=p/(tag+'.json')
    with dest.open('x')as f:json.dump(report,f,indent=2)
    print('duration',round(time.monotonic()-start,2))
if __name__=='__main__':main(sys.argv[1])
