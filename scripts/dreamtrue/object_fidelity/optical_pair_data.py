"""Immutable all-frame buffers, first observation, issued commands and causal forecasts.
Only held-out-fold pose predictors supply training inputs. Loss-only targets stay separate.
"""
from sample_actor_view import torch,key,length,rows,np
from prepare_surface_labels import train_examples,root as cache
from concurrent.futures import ThreadPoolExecutor
from surface_patches import root
import time
from pair_fit_streams import selected,dest as field_pack
from capture_light_residual import directory as sensor_store
def read_training(block,probe,signal=True):
    src=cache/'surface_video_fit'
    sorted_examples=selected(block)
    assert len(sorted_examples)==[0,96,240,432][block]
    alln=sum(map(length,sorted_examples)); keys=[key(r)for r in sorted_examples]
    assert not set(keys)&set(map(key,rows('dev')+rows('test')))
    def alloc(*shape,dtype=torch.float):return torch.empty(*shape,device="cuda",dtype=dtype)
    photos=alloc(alln,128,128,27,dtype=torch.uint8)
    ref=alloc(len(keys),128,128,5,dtype=torch.uint8)
    obs=alloc(alln,128,128,9,dtype=torch.uint8)
    uv=alloc(alln,128,128,2,dtype=torch.int16)
    # Masks are only available every 4th frame. The training objective uses the
    # exact GT appearance on every frame and soft weights from nearby annotations.
    masks=alloc(sum((length(r)+3)//4 for r in sorted_examples),128,128,2,dtype=torch.uint8)
    group=alloc(alln,dtype=torch.long)
    start=alloc(len(keys),dtype=torch.long);size=alloc(len(keys),dtype=torch.long)
    geom=alloc(alln,16)
    origins=alloc(alln,2);tops=alloc(len(keys),2);links=alloc(alln,20,3,4)
    def one(k):
        with np.load(src/(k+'.npz'))as data,np.load(field_pack()/(k+'.npz'))as b:
            v=b['crop'];stored=data['images']
            stored[...,:8]=v[...,:8];stored[...,16:21]=v[...,8:13];stored[...,24:]=v[...,13:]
            base=stored[...,:3];obs=base
            if signal:
                with np.load(sensor_store()/(k+'.npz'))as q:
                    base=q['lights'];obs=q['signal']
            return stored,data['first'],data['origin'],data['top'],b['flow'],data['pose'],data['tf'],data['target'],base,obs,data['masks']
    present=[i for i,k in enumerate(keys)if (src/(k+'.npz')).is_file() and (field_pack()/(k+'.npz')).is_file()and(not signal or (sensor_store()/(k+'.npz')).is_file())]
    if probe:present=present[:2]
    assert len(present)>=1 and (probe or len(present)==len(keys))
    t=time.monotonic();b=0;a=0;loaded=[];first=[]
    with ThreadPoolExecutor(3)as tp:
        wait=[tp.submit(one,keys[i])for i in present[:4]]
        for j,i in enumerate(present):
            arr=wait.pop(0).result()
            if j+4<len(present):wait.append(tp.submit(one,keys[present[j+4]]))
            x,image,origin,top,flow,pose,tf,target,sample,roundtrip,ann=arr
            assert len(x)==length(sorted_examples[i])
            first.append(a);loaded.append(keys[i]);start[j]=b;size[j]=len(x)
            loc=slice(b,b+len(x));group[loc]=j
            for dest,v in ((photos[loc],x),(ref[j],image[0]),(origins[loc],origin),(tops[j],top),
                      (uv[loc],flow),(geom[loc],pose),(links[loc],tf),(obs[loc,...,:3],target),
                      (obs[loc,...,3:6],sample),(obs[loc,...,6:],roundtrip),(masks[a:a+len(ann)],ann)):
                dest.copy_(torch.from_numpy(v))
            b+=len(x);a+=len(ann)
    print('loaded',len(loaded),b,alln,round(time.monotonic()-t,2),torch.cuda.max_memory_reserved()//1048576)
    return (photos[:b],uv[:b],group[:b],ref[:len(loaded)],origins[:b],geom[:b],tops[:len(loaded)],links[:b],start[:len(loaded)],size[:len(loaded)]),(obs[:b],masks[:a],torch.tensor(first,device='cuda')),loaded

