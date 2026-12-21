"""Causal appearance readout. Training labels, 3-D object assets, and future pixels are not inputs."""
from recall_apply import get_episode,indices,write,rows,length,key,home,cache,pred,source,sha
from surface_memory import SurfaceMemory
from fine_memory import FineMemory
from concurrent.futures import ThreadPoolExecutor
import time,torch,sys,numpy as np,json

def model(name):
    fine=name in ('bands','judge')
    weights=torch.load(home/(('fine_' if fine else 'surface_')+name+'.pt'),weights_only=True,map_location='cpu')
    net=(FineMemory() if fine else SurfaceMemory()).eval().cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(weights['net'])
    print(name,weights['step'])
    return net

@torch.inference_mode()
def apply(data,models,variants):
    crops,rect,hidx,aligned,frames=data
    curr=torch.as_tensor(crops[1:],device='cuda').permute(0,3,1,2).float()/255.
    rect=torch.as_tensor(rect,device='cuda').long()
    seq=torch.as_tensor(frames,device='cuda')
    assert torch.equal(seq[indices(rect)],curr[:,:3].permute(0,2,3,1).mul(255.).round().byte())
    out={k:[]for k in variants}
    with torch.autocast('cuda',torch.bfloat16):
        for at in range(1,len(curr),24):
            sl=slice(at,at+24)
            y=torch.as_tensor(aligned[sl],device='cuda').float()/255.
            x=curr[sl]
            for k in variants:
                name,mode=k.split('_')
                frame=models[name](x,y,mode)[0]
                out[k].append(frame)
    ret={}
    for v,parts in out.items():
        patch=torch.cat(parts,0)
        assert torch.isfinite(patch).all()
        actual=seq.clone()
        actual[1:][indices(rect[1:])]=patch.permute(0,2,3,1).mul(255).round().byte()
        ret[v]=actual.cpu().numpy()
    return ret

def first(data,n):
    return tuple(v[:n+(i==0)]for i,v in enumerate(data))

def main():
    part,step,kind,phase,name,labels,rank,world=sys.argv[1:9]
    torch.set_num_threads(1)
    assert part=='dev'
    variants=labels.split(',')
    names=sorted({v.split('_')[0]for v in variants})
    models={v:model(v)for v in names}
    target=home/(part+'_'+name+step)
    target.mkdir(exist_ok=True)
    obj={v:sha(home/(('fine_' if v in ('bands','judge')else 'surface_')+v+'.pt'))for v in names}
    conf=target/('config'+rank+'.json')
    if conf.exists():assert json.loads(conf.read_text())==obj
    else:conf.write_text(json.dumps(obj))
    items=sorted(rows(part),key=length,reverse=True)[int(rank)::int(world)]
    if phase=='probe':items=items[:1]
    with ThreadPoolExecutor(4)as pool:
        pending=[]
        t=time.time()
        for j,r in enumerate(items):
            if all(pred(target/k,r).exists()for k in variants):continue
            data=get_episode(r,part,kind,step)
            out=apply(data,models,variants)
            if phase=='probe':
                short=apply(first(data,49),models,variants)
                for k in variants:assert np.array_equal(short[k],out[k][:49])
                print('equal output prefix',len(short),len(out[variants[0]]))
            for v in pending:v.result()
            pending=[pool.submit(write,pred(target/k,r),a,1)for k,a in out.items()]
            if j%8==0:print(j,len(items),int(time.time()-t))
        for v in pending:v.result()
    print('done',round(torch.cuda.max_memory_allocated()/2**20),'MiB',int(time.time()-t))
if __name__=='__main__':main()
