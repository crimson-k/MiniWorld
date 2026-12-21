"""Output trained dynamic decoder / fixed-anchor diagnostic on C. No object metadata."""
import torch,os,sys,time,json
import numpy as np
from pathlib import Path
from eval_rgb import write
from fit_motion import native,p
from fit_patch_surface import setup
from patch_surface_bank import PatchSurfaceBank
from rgb_io import rows,key,pred,D,robot,length,read_video,sha
from material_windows import cases

def observed(r):
    with np.load(native('dev','4000')/(key(r)+'.npz'),allow_pickle=False)as f:
        emitted=f['bgr']
    assert len(emitted)==length(r)
    return emitted,read_video(D/r['video'],[0]),robot(r,range(len(emitted)))

@torch.no_grad()
def apply(fixed,model,args):
    transfer=lambda a:torch.as_tensor(a,device='cuda').permute(0,3,1,2).float()/255
    emitted,anchor,cmd=[transfer(x) for x in args]
    names={'surfaceattn':'both','surfaceanchor':'nodynamic'}
    b=12
    out={k:[emitted[:1]]for k in names}
    for i in torch.arange(1,len(emitted),device=emitted.device).split(b):
        m=len(i)
        j=torch.cat((i,i[-1:].expand(b-m)))
        now=emitted[j]
        first=anchor.expand(b,-1,-1,-1)
        ids=(j[:,None]-j.new_tensor([1,4,16])[None]).clamp_min_(0)
        assert (ids<j[:,None]).all()
        past=emitted[ids]
        fk=cmd[j]
        with torch.autocast('cuda',torch.bfloat16):
            field,vis,_=fixed(now,first,fk,past)
            for name,variant in names.items():
                y=model(now,first,fk,past,field,vis,variant)[0]
                out[name].append(y[:m].clamp(0,1))
    def unroll(v):
        z=torch.cat(v)
        assert torch.isfinite(z).all()and len(z)==len(emitted)
        return z.permute(0,2,3,1).mul(255).round().byte().cpu().numpy()
    return {k:unroll(v)for k,v in out.items()}

def main():
    t=time.monotonic()
    probe=sys.argv[1]=='probe';torch.set_num_threads(1)
    base=p/'material_patch_distill.pt'
    info=json.loads(base.with_suffix('.json').read_text())
    assert sha(base)==info['model']
    assert not set(info['train'])&{key(r)for r in rows('dev')}
    fixed=setup()
    head=PatchSurfaceBank().cuda().to(memory_format=torch.channels_last).eval()
    head.load_state_dict(torch.load(base,map_location='cpu',weights_only=True)['net'])
    sub=sorted([r for r in rows('dev') if r['task']+'__'+str(r['source_episode_index'])in cases],key=length,reverse=True)
    assert len(sub)==8 and all(r['split']=='train'for r in sub)
    for r in sub[:1]if probe else sub[1:]:
        args=observed(r)
        results=apply(fixed,head,args)
        if probe:
            earlier=apply(fixed,head,(args[0][:61],args[1],args[2][:61]))
            assert all(np.array_equal(earlier[k],results[k][:61])for k in results)
            print('prefix exact',flush=True)
        for tag,generated in results.items():
            path=pred(p/('train_'+tag+'4000'),r)
            assert not path.exists(),path
            write(path,generated,0)
        print(key(r),length(r),round(time.monotonic()-t,2),'peak',torch.cuda.max_memory_reserved()//1048576,flush=True)
if __name__=='__main__':main()
