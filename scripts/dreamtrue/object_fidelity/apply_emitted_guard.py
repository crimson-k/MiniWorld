"""Read only generated C rollout tensors and frozen networks, then compare to independently written scores."""
import numpy as np,os,sys,torch,time
from pathlib import Path as P
from rgb_io import key,rows,length,sha
from emitted_guard import heatmaps,load_steward,localize,utility,Steward,LatentReader,home
from material_windows import cases
root=P(os.environ['scene'])/'native_dev_4000'/'raw'
@torch.no_grad()
def classify(x,reader,model):
    out=[]
    # Each frame sees itself and pre-existing frames only. No target or physical quantity is loaded.
    a=x[:1]
    for begin in range(0,len(x),32):
        z=x[begin:begin+32]
        old=torch.cat([x[max(0,begin-1):max(0,begin-1)+1],z[:-1]])
        mask=reader(z,old,a.expand_as(z)).sigmoid()
        vis,whole,sharp=mask.chunk(3,1)
        masks=torch.nn.functional.avg_pool2d(torch.cat([vis,torch.maximum(vis,whole),torch.minimum(vis,sharp)],1),4)
        q,v,o=model(z,old,a.expand_as(z),masks)
        out.append(torch.cat([utility(q)[:,None],v,o.sigmoid(),q.sigmoid()],1))
    return torch.cat(out).numpy()
def main():
    dry=sys.argv[1]=='probe'
    torch.set_num_threads(1)
    model=Steward().eval().requires_grad_(False)
    reader=LatentReader().eval().requires_grad_(False)
    reader.load_state_dict(torch.load(home/'reader.pt',map_location='cpu',weights_only=True)['net'])
    model.load_state_dict(torch.load(home/'emitted_guard.pt',map_location='cpu',weights_only=True)['weights'])
    starts=[];keys=[];allsc=[]
    ix=[r for r in rows('dev') if r['task']+'__'+str(r['source_episode_index'])in cases]
    assert len(ix)==8
    for r in sorted(ix,key=length,reverse=True)[:1 if dry else 8]:
        assert r['split']=='train'
        with np.load(root/(key(r)+'.npz'))as src:x=torch.from_numpy(src['latent'][0].transpose(1,0,2,3)).float().contiguous()
        tags=classify(x,reader,model)
        if dry:
            short=classify(x[:21],reader,model)
            print('prefix',np.max(np.abs(short-tags[:21])))
            assert np.max(np.abs(short-tags[:21]))<2e-4
        starts.extend([len(starts)]*len(x))
        keys.append(key(r));allsc.append(tags)
    path=home/('emitted_predicted_only'+('_probe'if dry else '')+'.npz')
    np.savez(path,start=starts,scores=np.vstack(allsc),files=keys,source=sha(P(__file__)),model=sha(home/'emitted_guard.pt'))
    print('clips',len(ix),'groups',len(starts))
if __name__=='__main__':main()
