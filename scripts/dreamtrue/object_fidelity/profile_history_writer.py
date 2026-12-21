"""Training-only diagnostics for the dynamic writer, without changing deployed checkpoints."""
from pathlib import Path
import os,sys,time,json
import torch,numpy as np
import torch.nn.functional as F
from types import SimpleNamespace
from miniworld.object_memory import ObjectMemory
from rgb_io import O,rows,key
p=Path(os.environ['mem'])
cache=Path(os.environ['mc'])
def read_base():
    a=json.loads((O/'4000step'/'C'/'launch.json').read_text())['args']
    ckpt=torch.load(a[a.index('--checkpoint')+1],weights_only=False,map_location='cpu',mmap=True)
    raw=ckpt.get('ema_model',ckpt.get('model',ckpt))
    prefix='net.object_memory.'
    w={k[len(prefix):]:v for k,v in raw.items() if k.startswith(prefix)}
    ids=sorted({int(k.split('.')[1])for k in w if k.startswith('readers.')})
    dim=w['readers.'+str(ids[0])+'.out.weight'].shape[0]
    net=SimpleNamespace(x_embedder=SimpleNamespace(proj=SimpleNamespace(out_channels=dim)),vace=SimpleNamespace(layers=ids))
    result=ObjectMemory(net)
    result.load_state_dict(w,strict=True)
    return result.eval().requires_grad_(False)
def sample(name):
    with np.load(cache/'emitted_supervision'/('fit_4000_'+name+'.npz'))as a:
        signal=torch.tensor(a['latent'],dtype=torch.float32)
        quality=torch.tensor(a['labels'][:,0],dtype=torch.float32)
    target=torch.tensor(np.load(cache/'gt'/(name+'.npy')),dtype=torch.float32)
    assert signal.shape==target.shape and signal.shape[1:]==(48,15,20)
    return signal,target,quality
def clip(x):
    return x.transpose(0,1).unsqueeze(0)
def read_error(net,bank,ref):
    error=[]
    for reader in net.readers.values():
        q=bank.new_zeros((bank.shape[0],4,reader.out.weight.shape[0]))
        y=reader(q,bank)
        z=reader(q,ref)
        error.append((y-z).square().mean().sqrt()/z.square().mean().sqrt().clamp_min(1e-6))
    return torch.stack(error).mean().item()
def rms(t):return t.square().mean().sqrt().item()

@torch.inference_mode()
def diagnostics(phase):
    torch.set_num_threads(1);torch.manual_seed(1712)
    net=read_base()
    permitted={key(r)for r in rows('fit')if r['split']=='train'}
    cases=sorted(f.stem[9:] for f in (cache/'emitted_supervision').glob('fit_4000_*.npz'))
    assert set(cases)<=permitted
    assert len(cases)==96
    if phase=='probe':cases=sorted(cases,key=lambda n:-(cache/'gt'/(n+'.npy')).stat().st_size)[:2]
    stats=[];tim=time.monotonic()
    for n in cases:
        x,g,quality=sample(n)
        origin=net._seed(clip(x[:1]))
        actual=oracle=origin
        for i in range(0,len(x),2):
            y=net._advance(actual,clip(x[i:i+2]))
            z=net._advance(oracle,clip(g[i:i+2]))
            gate=quality[i:i+2].mean().item()
            stats.append([gate,rms(y-actual),rms(z-oracle),rms(y-z),rms(origin-z),rms(y[:,16:]-y[:,16:].mean(1,keepdim=True)),read_error(net,y,z),read_error(net,origin,z),read_error(net,y,actual)])
            actual,oracle=y,z
    result={'trajectory_count':len(cases),'chunks':len(stats),'columns':['quality','change','teacher_change','distance','anchor_dist','diversity','read_error','anchor_read_error','read_change']}
    stats=np.array(stats)
    for mode,mask in {'all':np.ones(len(stats),bool),'clear':stats[:,0]>=.82,'damaged':stats[:,0]<=.60}.items():
        a=stats[mask]
        if len(a):
            result[mode]=dict(n=len(a),mean=a.mean(0).tolist(),median=np.median(a,axis=0).tolist())
            print(mode,len(a),a.mean(0).round(5))
    print('time',round(time.monotonic()-tim,2))
    dest=p/('history_writer_diagnostic_'+phase+'.json')
    with dest.open('x')as f:json.dump(result,f,indent=2)
if __name__=='__main__':diagnostics(sys.argv[1])
