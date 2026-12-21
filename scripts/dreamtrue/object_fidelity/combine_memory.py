"""Frame-synchronous field memory and registered visual patches, both computed in causal order."""
from recall_apply import get_episode
from surface_retrieval import layers,fuse
from read_field import FieldMemory,inference
from memory_crops import *
from eval_rgb import write

def get_net():
    file=home/'read_field.pt'
    m=FieldMemory().eval().cuda().to(memory_format=torch.channels_last)
    d=torch.load(file,weights_only=True,map_location='cpu')
    m.load_state_dict(d['net'])
    return m,sha(file)

def load_data(r,part,step):
    crop,rect,ix,warp,seq=get_episode(r,part,'C',step)
    first=read_video(D/r['video'],[0])
    fk=robot(r,range(len(seq)))
    return first,seq,fk,crop[1:],rect,warp

@torch.inference_mode()
def run(net,data,tags):
    first,seq,fk,crop,rect,warp=data
    cv=lambda v:torch.from_numpy(v).cuda().permute(0,3,1,2).float()/255.
    versions=sorted(set('first' if k=='anchor' else 'all' for k in tags))
    pics=inference(net,cv(seq),cv(first),cv(fk),versions)
    x=cv(crop)
    bbox=torch.from_numpy(rect).cuda().long()
    variants={k:[]for k in tags}
    for start in range(1,len(seq),16):
        i=slice(start,start+16)
        field=torch.as_tensor(warp[i],device=x.device).float()/255.
        pack=layers(x[i],field)
        lookup=indices(bbox[i])
        for key_ in tags:
            frame='first' if key_=='anchor'else'all'
            local=pics[frame][i].permute(0,2,3,1)[lookup].permute(0,3,1,2)
            y=fuse(x[i],local,pack,key_)
            variants[key_].append(y)
    output={}
    for tag in tags:
        p=pics['first' if tag=='anchor'else'all'].clone().permute(0,2,3,1)
        p[1:][indices(bbox[1:])]=torch.cat(variants[tag]).permute(0,2,3,1)
        assert torch.isfinite(p).all()
        output[tag]=p.mul(255).round().byte().cpu().numpy()
    return output

def main():
    part,step,rank,world,stage,tag,variants=sys.argv[1:8]
    assert part=='dev'
    tags=variants.split(',')
    out=home/(part+'_'+tag+step)
    out.mkdir(exist_ok=True)
    net,h=get_net()
    spec=dict(field=h,silhouette=sha(home/'silhouette.pt'),tags=tags,version=sha(Path('surface_retrieval.py')))
    cfg=out/('config'+rank+'.json')
    if cfg.exists():assert json.loads(cfg.read_text())==spec
    else:cfg.write_text(json.dumps(spec))
    items=sorted(rows(part),key=length,reverse=True)[int(rank)::int(world)]
    if stage=='probe':items=items[:1]
    t=time.time()
    with ThreadPoolExecutor(4)as pool:
        pending=[]
        for i,r in enumerate(items):
            if all(pred(out/k,r).is_file()for k in tags):continue
            d=load_data(r,part,step)
            result=run(net,d,tags)
            if stage=='probe':
                cut=run(net,tuple(v[:49]for v in d),tags)
                for k in tags:
                    assert np.array_equal(cut[k],result[k][:49]),k
                print('prefix stable',len(tags))
            for u in pending:u.result()
            pending=[pool.submit(write,pred(out/k,r),v,1)for k,v in result.items()]
            if i%5==0:print(i,len(items),round(time.time()-t,2))
        for u in pending:u.result()
    print('peak',round(torch.cuda.max_memory_allocated()/2**20),'time',round(time.time()-t,1))
if __name__=='__main__':main()
