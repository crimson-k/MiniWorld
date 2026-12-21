"""CPU-only selective export of MiniWorld canonical memory. No inference or state writes."""
import base64,resource,json,os,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from miniworld.canonical_memory import CanonicalMemory
torch.set_num_threads(1)
def b64(y):
    return base64.b64encode(y).decode()
def rows(split):
    return [json.loads(x) for x in (Path(os.environ['data'])/('metadata_'+split+'.jsonl')).read_text().splitlines()]
def snapshot(g,step):
    folder=next((Path(os.environ['mw'])/'outputs').glob('robotwin_320x240_6tasks_mixed600_20261212_dreamtrue_canonical_memory_full_droid0p5b/run_20261218_grad'+g))
    args=json.loads((folder/'launch.json').read_text())['args']
    inputs=Path(args[args.index('--canonical_dir')+1])
    meta=json.loads((inputs/'manifest.json').read_text())
    f=next(folder.glob('epoch_*_step_%08d.pt'%step))
    ck=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    assert ck['global_step']==step
    state={k.split('net.vace.atlas.')[1]:v for k,v in ck['model'].items() if k.startswith('net.vace.atlas.')}
    atlas=CanonicalMemory(state['query.weight'].shape[1]).eval()
    atlas.load_state_dict(state,strict=True)
    pairs=sorted(set(q['pair'] for q in rows('train')))
    assert len(pairs)==240
    quality=atlas.quality.numpy()
    counts=atlas.counts.numpy()
    assert np.sum(counts)==atlas.writes.item()
    rec=[]
    for j in range(240):
        views=[]
        for k in range(6):
            if quality[j,k]<=0:continue
            c=atlas.clouds[j,k].float().numpy()
            assert c.shape==(512,6) and np.isfinite(c).all() and abs(c[:,:3]).max()<=1.001
            assert c[:,3:].min()>=0 and c[:,3:].max()<=1.001
            # XYZ, millimetres x 100, and original colour channel order reversed from BGR.
            xyz=np.rint(c[:,:3]*17600).astype('<i2')
            rgb=np.rint(c[:,5:2:-1]*255).astype('u1')
            views.append([k+1,int(counts[j,k]),round(float(quality[j,k]),5),atlas.normals[j,k].numpy().astype(float).round(5).tolist(),b64(xyz.tobytes()+rgb.tobytes())])
        rec.append(views)
    # Use the actual lookup function on the first-frame crop only. No future images or target poses.
    test=[];images=[]
    for rr in rows('test'):
        name=rr['task']+'__'+str(rr['episode_index'])
        p=inputs/'test'/(name+'.npz')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['test'][name][2]
        with np.load(p,allow_pickle=False)as z:
            images.append(z['anchor'])
        test.append([rr['task'],int(rr['source_episode_index'])])
    ref=torch.as_tensor(np.stack(images)).float()/255.
    with torch.inference_mode():
        # Same lookup in eval. Record indices by identifying the retrieved stored views below.
        atlas.eval()
        configs=[]
        for i,r in enumerate(ref):
            cloud,q,d,w,thumb=atlas.lookup(r[None],None)
            chosen=[]
            for k,c in enumerate(cloud[0]):
                ix=torch.where((atlas.clouds==c.half()).flatten(1).all(1))[0]
                assert len(ix)>=1
                if len(ix)>1:
                    g0,c0,t0=atlas.describe(torch.cat((thumb,atlas.photos),0))
                    sim=g0[:1]@g0[1:].T
                    if k>=2:sim=.32*sim+.68*(c0[:1]@c0[1:].T)-.55*torch.cdist(t0[:1],t0[1:])
                    ix=sim.masked_fill(atlas.quality.amax(1)<=0,-1e4).topk(2).indices[0,k%2:k%2+1]
                    assert torch.equal(atlas.clouds[ix[0]].float(),c)
                chosen.append([int(ix[0]),round(float(w[0,k]),6)])
            configs.append(chosen)
    obj=dict(step=step,g=g,model=f.name,writes=int(counts.sum()),pairs=pairs,bank=rec,test=test,lookup=configs,weights=ck['meta']['canonical_losses'])
    target=Path(os.environ['out'])/(str(step)+'step')/('CanonicalMemory_G'+g)/'pointcloud.js'
    body=('window.POINTS["'+g+'_'+str(step)+'"]='+json.dumps(obj,allow_nan=False,separators=(',',':'))+';\n').encode()
    t=target.with_suffix('.js.tmp')
    t.write_bytes(body);t.replace(target)
    print(g,step,'scenes',sum(bool(t)for t in rec),'views',sum(map(len,rec)),'writes',counts.sum(),'MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,len(body),hashlib.sha256(body).hexdigest(),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:
        snapshot(*[g.split('_')[0],int(g.split('_')[1])])

