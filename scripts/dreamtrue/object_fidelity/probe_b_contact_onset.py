"""Check if contact timing can be inferred from initial geometry and command
coordinates, independently of video generation. Nothing reads future camera
images. Finger templates use the command renderer, not robot observations.
"""
from probe_b_initial_depth import *
import torch
from torch import nn
from torch.nn import functional as F

def describe(r,geo,d,model):
    center=geo[-1]
    xf=fk(r)
    phi=scale(geo,model)
    selected=(levels>=phi*.6-.05)&(levels<=phi*1.1+.05)
    close=np.min(d[selected],axis=0)
    v=xf[...,:3]
    pad=xf[...,3]+xf[...,0]*.055
    q=pad.mean(-2)
    width=np.linalg.norm(pad[:,:,0]-pad[:,:,1],axis=-1)[...,None]
    rel=q-center
    delta=np.concatenate([np.zeros_like(rel[:1]),np.diff(rel,axis=0)])
    delta4=(rel-rel[np.maximum(np.arange(len(q))-4,0)])*.25
    unit=v[:,:,0]
    local=np.einsum('bri,brij->brj',rel,unit)
    z=np.concatenate([np.tanh(local/.08),np.tanh(rel/.08),width*10.,delta*50.,delta4*50.,
        np.exp(-np.linalg.norm(rel,axis=-1,keepdims=True)/.06)],-1)
    t=np.exp(-np.linalg.norm(rel,axis=-1,keepdims=True)*25.)
    # Shared geometry; do not look up objects or tasks.
    pool=(t*z).sum(1)/t.sum(1).clip(1e-7)
    shape=features(*geo)
    shp=np.clip((shape-model['mean'])/model['std'],-3.,3.)
    cont=np.concatenate([d.T/.065,np.exp(-d.T/.008),close[:,None]/.065,pool],-1)
    past=cont[np.maximum(np.arange(len(cont))-3,0)]
    f=np.concatenate([cont,cont-past,np.broadcast_to(np.r_[shp,phi],(len(cont),len(shp)+1))],axis=-1)
    assert np.isfinite(f).all()
    return f.astype('f'),close
def build(split,limit):
    assert split in ('fit','dev')
    with np.load(home/'depth_probe'/'fit.npz')as z:model=dict(z)
    subset=rows(split)
    if limit:subset=sorted(subset,key=lambda r:-r['raw_length'])[:limit]
    result=[]
    for r in subset:
        info=initial(r)
        with np.load(home/'depth_probe'/split/(key(r)+'.npz'))as data:
            f,close=describe(r,info,data['distances'],model)
            target=int(data['index'])
        result.append((f,close,target))
    n=max(len(z[0])for z in result)
    x=torch.zeros((len(result),n,f.shape[1]))
    p=torch.zeros((len(result),n))
    mask=torch.zeros_like(p,dtype=torch.bool)
    times=[]
    for i,(f,c,y)in enumerate(result):
        x[i,:len(c)]=torch.from_numpy(f)
        mask[i,:len(c)]=True
        times.append(y)
        if y>=0:p[i,:len(c)]=torch.exp(-.5*((torch.arange(len(c))-y)/1.65)**2)
    return x,p,mask,np.array(times)
class Onset(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(ch,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)
def train(seed,fit,dev,iters,trial):
    torch.manual_seed(seed);x,t,ok,times=fit
    model=Onset(x.shape[-1])
    optim=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
    for i in range(iters):
        idx=torch.randint(len(x),(24,))
        x1=x[idx];n=x1.shape[1]
        t1=t[idx]
        optim.zero_grad(set_to_none=True)
        logit=model(x1)
        l=F.binary_cross_entropy_with_logits(logit,t1,pos_weight=torch.tensor(3.5),reduction='none')
        loss=l[ok[idx]].mean()
        loss.backward()
        optim.step()
    if not trial:
        path=home/'depth_probe'/f'onset_{seed}.pt'
        with path.open('xb')as f:
            torch.save(dict(ch=x.shape[-1],weights=model.state_dict(),fit_count=len(x)),f)
    print('complete',seed,'loss',float(loss.detach()))
    with torch.no_grad():return model(dev[0]).sigmoid().masked_fill(~dev[2],0).numpy()
def summary(q,labels):
    a=q.argmax(1);v=q.max(1)
    for limit in (.3,.5,.7):
        yes=v>=limit;err=np.abs(a[labels>=0]-labels[labels>=0])
        print('O',limit,'true',sum(labels>=0),'neg',sum(labels<0),'found near 2/4/8',*[sum(yes&(labels>=0)&(np.abs(a-labels)<=d))for d in (2,4,8)],'false',sum(yes&(labels<0)),'median abs',np.median(err))
    print('missed dev indices',[(i,round(float(v[i]),2),int(y),int(a[i]))for i,y in enumerate(labels) if ((y>=0)and (abs(a[i]-y)>4 or v[i]<.5)) or ((y<0)and v[i]>=.5)])
if __name__=='__main__':
    torch.set_num_threads(1)
    trial='--trial'in sys.argv
    fit=build('fit',25 if trial else None)
    dev=build('dev',6 if trial else None)
    models=[]
    for seed in ([19]if trial else [19,71,42]):
        models.append(train(seed,fit,dev,3 if trial else 640,trial))
    summary(np.mean(models,0),dev[-1])
