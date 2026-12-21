"""Render a causal memory variant from frame-local and registered visual features. No reference labels."""
from memory_crops import *
from recall import recall,enhance
from eval_rgb import write

def get_episode(r,part,kind,step):
    base=cache/(part+'_'+kind+step+'_s1')
    match=base.with_name(base.name+'_aligned')
    with np.load(base/(key(r)+'.npz'))as d:
        rect=d['rect'][1:].copy()
        crop=d['crop'].copy()
    with np.load(match/(key(r)+'.npz'))as d:
        ix=d['bank'].copy()
        warp=d['pairs'].copy()
    assert len(ix)==length(r) and (ix<=np.arange(len(ix))[:,None]).all()
    assert len(crop)==len(rect)+1==len(warp)+1
    seq=read_video(pred(source(part,step,kind),r),range(length(r)))
    return crop,rect,ix,warp,seq

@torch.inference_mode()
def calculate(data,device='cuda',options=None):
    crop,rect,ix,warp,seq=data
    x=torch.from_numpy(crop).to(device).permute(0,3,1,2).float()/255.
    rect=torch.as_tensor(rect,device=device).long()
    ix=torch.as_tensor(ix,device=device).long()
    versions={k:[] for k in options}
    for it in torch.arange(1,len(warp),device=device).split(24):
        z=torch.as_tensor(warp[it[0].item():it[-1].item()+1],device=device).float()/255
        current=x[it+1]
        ref=x[ix[it]]
        matched=recall(current,ref,z.flatten(0,1))
        for k in versions:versions[k].append(enhance(current,matched,k))
    full=torch.as_tensor(seq,device=device)
    assert torch.equal(full[indices(rect)],x[1:,:3].permute(0,2,3,1).mul(255.).round().byte())
    result={}
    for tag,list_ in versions.items():
        tiles=torch.cat(list_,0)
        assert torch.isfinite(tiles).all()
        pixels=full.clone()
        pixels[1:][indices(rect[1:])]=tiles.permute(0,2,3,1).mul(255.).round().byte()
        result[tag]=pixels.cpu().numpy()
    return result

def main():
    torch.set_num_threads(1)
    part,kind,step,phase,name,variants=sys.argv[1:]
    options=variants.split(',')
    assert part=='dev'
    dst=home/(part+'_'+name+step)
    dst.mkdir(exist_ok=True)
    candidates=sorted(rows(part),key=length,reverse=True)
    if phase=='probe':candidates=candidates[:1]
    t=time.time()
    with ThreadPoolExecutor(4)as pool:
        pending=[]
        for j,r in enumerate(candidates):
            if all(pred(dst/k,r).exists()for k in options):continue
            data=get_episode(r,part,kind,step)
            result=calculate(data,options=options)
            for v in pending:v.result()
            pending=[pool.submit(write,pred(dst/k,r),v,1) for k,v in result.items()]
            if j%10==0:print(j,len(candidates),round(time.time()-t,2))
        for v in pending:v.result()
    print('done',int(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
