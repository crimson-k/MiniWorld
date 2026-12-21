"""Streaming read-out. The first picture and generated history are the only image references."""
import json,os,sys,time
from pathlib import Path as P
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from rgb_io import D,key,rows,read_video,pred,robot,sha,length
from fit_motion import native
from motion_memory import ShortMemory
from eval_rgb import write

p=P(os.environ['mem'])
def load_model(name):
    ck=p/('motion_'+name+'.pt')
    weights=torch.load(ck,map_location='cpu',weights_only=True)
    assert weights['version']=='native_patch_v1'
    model=ShortMemory(weights['mode']).to('cuda',memory_format=torch.channels_last).eval()
    model.load_state_dict(weights['net'])
    desc=json.loads(ck.with_suffix('.json').read_text())
    assert desc['best_step']==weights['step']
    assert not (set(desc['trained']+desc['dev'])&set(map(key,rows('test'))))
    return model,dict(weights=sha(ck),iteration=weights['step'],offsets=desc['memory'])

def tensor(x):
    return torch.as_tensor(x,device='cuda').permute(0,3,1,2).float()/255.

@torch.inference_mode()
def read(model,current,first,arm,tags,offsets=(-1,-4,-16)):
    # Batch independent queries for throughput. The final group uses a repeat of the last
    # available image for padding. It has no dependency on the following chunk.
    assert max(offsets)<0 and len(offsets)==3
    dest={k:[current[:1]]for k in tags}
    for ix in torch.arange(1,len(current),device=current.device).split(16):
        n=len(ix)
        ix=torch.cat((ix,ix[-1:].expand(16-n)))
        h=(ix[:,None]+ix.new_tensor(offsets)[None]).clamp_min(0)
        now=current[ix]
        references=current[h]
        with torch.autocast('cuda',torch.bfloat16):
            for k in tags:
                assert k in ('all','first','history','empty','copy')
                y=now if k=='copy' else model(now,first.expand(len(now),-1,-1,-1),arm[ix],references,k)[0]
                dest[k].append(y[:n].clamp(0,1))
    return {k:torch.cat(v)for k,v in dest.items()}

@torch.inference_mode()
def main():
    part,step,mode,choices,name,label,rank,world=sys.argv[1:9]
    assert part in ('dev','test') and step in ('4000','3000')
    torch.set_num_threads(1)
    model,metadata=load_model(name)
    tags=choices.split(',')
    assert part=='dev'
    from remember_patches import ReadAppearance
    from fine_memory import FineMemory
    from transfer_patches import retrieve
    from memory_crops import read_net
    detector=read_net()
    edge=FineMemory().to('cuda',memory_format=torch.channels_last).eval()
    edge.load_state_dict(torch.load(p/'reproject_edge.pt',map_location='cpu',weights_only=True)['net'])
    net=ReadAppearance().to('cuda',memory_format=torch.channels_last).eval()
    info=torch.load(p/'look_marks.pt',weights_only=True,map_location='cpu')
    assert info['version']=='cross_surface_k5_v2'
    net.load_state_dict(info['net'])
    metadata.update({n:sha(p/n)for n in ('silhouette.pt','reproject_edge.pt','look_marks.pt')})
    metadata.update({n:sha(P(n)) for n in ('remember_patches.py','transfer_patches.py','train_material.py')})
    def run(model,cur,initial,arm,tags,offsets):
        grid=read(model,cur,initial,arm,['all'],offsets)
        return retrieve(detector,initial,cur,arm,grid,tags,(edge,net))
    cases=sorted(rows(part),key=length,reverse=True)
    assert len(cases)==(48 if part=='dev'else 120)
    cases=cases[int(rank)::int(world)]
    source=native(part,step)
    dest=p/(part+'_'+label+step)
    dest.mkdir(exist_ok=True)
    record=dict(part=part,stage=step,name=name,metadata=metadata,tags=tags,source=str(source))
    file=dest/('config_'+rank+'.json')
    if file.exists():assert json.loads(file.read_text())==record
    else:file.write_text(json.dumps(record,indent=2))
    print(record)
    if mode=='probe':cases=cases[:1]
    t=time.monotonic()
    with ThreadPoolExecutor(3)as tp:
        pending=[]
        for i,r in enumerate(cases):
            if all(pred(dest/k,r).is_file()for k in tags):continue
            n=length(r)
            with np.load(source/(key(r)+'.npz'),allow_pickle=False)as raw:
                cur=tensor(raw['bgr'])
            assert len(cur)==n
            initial=tensor(read_video(D/r['video'],[0]))
            arm=tensor(robot(r,range(n)))
            args=model,cur,initial,arm,tags,metadata['offsets']
            y=run(*args)
            if mode=='probe':
                for count in (5,46,81):
                    partial=run(model,cur[:count],initial,arm[:count],tags,metadata['offsets'])
                    for k in tags:
                        err=(y[k][:count]-partial[k]).abs().max().item()
                        print('prefix',count,k,err)
                        assert err==0 and torch.equal(y[k][0],cur[0])
            for q in pending:q.result()
            pending=[]
            for k,img in y.items():
                assert torch.isfinite(img).all()
                a=img.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
                pending.append(tp.submit(write,pred(dest/k,r),a,0))
            if i%8==0:print(i+1,len(cases),n,round(time.monotonic()-t,2))
        for q in pending:q.result()
    print('seconds',round(time.monotonic()-t,1),'peak',round(torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':main()
