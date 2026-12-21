"""Estimate empirical camera modulation from the 432 fitting trajectories only.
Measure *where* prescribed detail is missing, and where not to enhance a silhouette.
All labels appear on this supervision side only, not as network features.
"""
import torch,sys,time,json
from torch.nn import functional as F
from clip_material_buffer import load,root
from video_patch_motion import cat
def grey(x):
    return x[:,0:1]*.114+x[:,1:2]*.587+x[:,2:]*.299
def blur(x):
    y=F.pad(x,(1,1,1,1),'replicate')
    z=.25*(y[:,:,2:]+y[:,:,:-2])+.5*y[:,:,1:-1]
    return .25*(z[:,:,:,2:]+z[:,:,:,:-2])+.5*z[:,:,:,1:-1]
def avg(x,k):
    return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
def low(x,k):
    return -F.max_pool2d(-x,k,1,k//2)
def high(x,k):
    return F.max_pool2d(x,k,1,k//2)
def frequencies(x):
    a=blur(x); b=blur(blur(a));c=avg(b,5)
    return x-a,a-b,b-c
def pieces(obs):
    return cat(*frequencies(grey(obs)))
def measure(probe):
    torch.set_num_threads(1);torch.manual_seed(321)
    x,y,keys=load(probe)
    photos,uv,group,ref,origins,pose,top,links,start,size=x
    obs,masks,a=y
    # Fitting-only local contrast and gradient ratios, separate from model inputs.
    result=torch.zeros((4,4,3,4),device='cuda',dtype=torch.double)
    timeline=time.monotonic()
    for block in torch.arange(0,len(group),4,device='cuda').split(64):
        g=group[block]
        ix=start[g]+(block-start[g])//4*4
        m=masks[a[g]+(ix-start[g])//4].permute(0,3,1,2)/255.
        x=photos[ix].permute(0,3,1,2).float()/255.
        gt,record=obs[ix].permute(0,3,1,2).float().div_(255.).chunk(2,1)
        arm=x[:,11:12]
        first=m[:,:1]
        core=low(first,5)
        near=high(first,5)-core
        edge=high(arm,5)*(1.-high(first,5))
        around=(high(m[:,1:],15)-high(first,5))*(1.-edge)
        layers=cat(core,near,edge,around)
        signals=[gt,record,x[:,:3],x[:,5:8]]
        d=pieces(torch.cat(signals,0)).reshape(4,len(block),3,128,128).flatten(3)
        cat2=layers.flatten(2)
        with torch.autocast('cuda',enabled=False):
            stats=torch.stack([d.abs(),d**2,d*d[0:1],torch.ones_like(d)],0)
            result+=torch.einsum('aqnbp,nkp->kqba',stats,cat2)
    rec=[]
    for a,l in enumerate(['interior','boundary','arm','neighbourhood']):
        mat=result[a]
        for i,label in enumerate(['gt','decoded','actor','c']):
            mass=mat[i,:,3]
            sig=(mat[i,:,0]/mass)*255.
            energy=(mat[i,:,1]/mass).sqrt()*255.
            ratio=mat[i,:,0]/mat[0,:,0]
            similarity=mat[i,:,2]/(mat[i,:,1]*mat[0,:,1]).sqrt()
            stats=[torch.stack([sig,energy,ratio,similarity]).cpu().numpy().round(4).tolist()]
            print(l,label,*stats);rec.append((l,label,stats))
    print('seconds',time.monotonic()-timeline)
    if not probe:
        with (root/'training_detail_response.json').open('x')as f:json.dump(rec,f)
if __name__=='__main__':measure('--probe'in sys.argv)

