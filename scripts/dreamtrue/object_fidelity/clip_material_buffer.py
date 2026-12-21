"""Immutable all-frame buffers, first observation, issued commands and causal forecasts.
Only held-out-fold pose predictors supply training inputs. Loss-only targets stay separate.
"""
from sample_actor_view import torch,key,length,rows,np
from prepare_surface_labels import train_examples,root as cache
from concurrent.futures import ThreadPoolExecutor
from surface_patches import root
import time
def load(probe):
    src=cache/('surface_video_pilot'if probe else 'surface_video_fit')
    sorted_examples=sorted(train_examples(),key=length,reverse=True)
    assert len(sorted_examples)==432
    alln=sum(map(length,sorted_examples)); keys=[key(r)for r in sorted_examples]
    assert not set(keys)&set(map(key,rows('dev')+rows('test')))
    def alloc(*shape,dtype=torch.float):return torch.empty(*shape,device="cuda",dtype=dtype)
    photos=alloc(alln,128,128,27,dtype=torch.uint8)
    ref=alloc(len(keys),128,128,5,dtype=torch.uint8)
    obs=alloc(alln,128,128,6,dtype=torch.uint8)
    uv=alloc(alln,128,128,2,dtype=torch.int16)
    # Masks are only available every 4th frame. The training objective uses the
    # exact GT appearance on every frame and soft weights from nearby annotations.
    masks=alloc(sum((length(r)+3)//4 for r in sorted_examples),128,128,2,dtype=torch.uint8)
    group=alloc(alln,dtype=torch.long)
    start=alloc(len(keys),dtype=torch.long);size=alloc(len(keys),dtype=torch.long)
    geom=alloc(alln,16)
    origins=alloc(alln,2);tops=alloc(len(keys),2);links=alloc(alln,20,3,4)
    def one(k):
        with np.load(src/(k+'.npz'))as data:
            return tuple(data[nm]for nm in ('images','first','origin','top','flow','pose','tf','target','observed','masks'))
    present=[i for i,k in enumerate(keys)if (src/(k+'.npz')).is_file()]
    assert len(present)>=2 and (probe or len(present)==len(keys))
    t=time.monotonic();b=0;a=0;loaded=[];first=[]
    with ThreadPoolExecutor(3)as tp:
        wait=[tp.submit(one,keys[i])for i in present[:4]]
        for j,i in enumerate(present):
            arr=wait.pop(0).result()
            if j+4<len(present):wait.append(tp.submit(one,keys[present[j+4]]))
            x,image,origin,top,flow,pose,tf,target,roundtrip,ann=arr
            assert len(x)==length(sorted_examples[i])
            first.append(a);loaded.append(keys[i]);start[j]=b;size[j]=len(x)
            loc=slice(b,b+len(x));group[loc]=j
            for dest,v in ((photos[loc],x),(ref[j],image[0]),(origins[loc],origin),(tops[j],top),
                      (uv[loc],flow),(geom[loc],pose),(links[loc],tf),(obs[loc,...,:3],target),
                      (obs[loc,...,3:],roundtrip),(masks[a:a+len(ann)],ann)):
                dest.copy_(torch.from_numpy(v))
            b+=len(x);a+=len(ann)
    print('loaded',len(loaded),b,alln,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    return (photos[:b],uv[:b],group[:b],ref[:len(loaded)],origins[:b],geom[:b],tops[:len(loaded)],links[:b],start[:len(loaded)],size[:len(loaded)]),(obs[:b],masks[:a],torch.tensor(first,device='cuda')),loaded
def get(packet,idx,stamps):
    x,uv,group,ref,origins,pose,top,links,start,size=packet
    g=group[idx]
    stamps=idx.new_tensor(stamps)
    k=torch.maximum(idx[:,None]-stamps[None],start[g,None])
    asim=lambda a:a.permute(0,3,1,2).float()/255.
    imgs=x[k].permute(0,1,4,2,3).float()/255.
    return imgs,uv[idx].float()/32.,asim(ref[g]),origins[k],pose[k],top[g],links[k]
def examples(ds,batch,stamps):
    x,y,keys=ds
    photos,uv,group,ref,origins,pose,top,links,start,size=x
    obs,masks,a=y
    # Sample adjacent pairs. No temporal interpolation of RGB.
    g=torch.randint(len(keys),(batch//2,),device='cuda')
    ix=start[g]+(torch.rand(len(g),device='cuda')*(size[g]-1)).long()
    idx=torch.cat([ix,ix+1])
    group_id=group[idx]
    f=idx-start[group_id];lo=f//4
    j=a[group_id]+lo
    k=a[group_id]+torch.minimum(lo+1,(size[group_id]-1)//4)
    mix=(f%4).float()[:,None,None,None]/4.
    alpha=torch.lerp(masks[j].float(),masks[k].float(),mix).permute(0,3,1,2)/255.
    target,rgb=obs[idx].permute(0,3,1,2).float().div_(255.).chunk(2,1)
    return get(x,idx,stamps),(target,rgb,alpha)

