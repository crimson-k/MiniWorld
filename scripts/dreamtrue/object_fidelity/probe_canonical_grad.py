"""Measure clean Flow / memory reconstruction / coordinate gradients at one immutable checkpoint."""
from pathlib import Path
import sys,os,time,json,random,math
import numpy as np, torch
from miniworld import train
from miniworld.canonical_memory import CanonicalMemory,Packets
from miniworld.dreamtrue import attach,render_timeline
from miniworld.render_cache import RenderCache,cached_render,collate_windows
from miniworld.vae.codec import load_wan22_vae,vae_encode
from torch.utils.data import DataLoader
torch.set_num_threads(1)
root=Path(os.environ['run']); out=root/'grad_calibration'
shard=int(sys.argv[1])
cfg=json.loads((root/'launch.json').read_text())
sys.argv=['probe',*cfg['args']]
args=train.parse_args()
assert cfg['global_batch']==16 and cfg['micro_batch']==2 and cfg['gradient_accumulation']==8 and cfg['checkpoint_stride']==0
args.wm_use_checkpoint=False;args.wm_chunk_flash_attention=True;args.wm_compact_time_conditioning=True
device=torch.device('cuda:0')
seed=21806
torch.manual_seed(seed+shard);np.random.seed(seed+shard);random.seed(seed+shard)
ds=train.build_dataset(args,randomize=True,color_aug=True)
ds.render_root=args.dreamtrue_frames
ds.render_cache=RenderCache(cfg['render_latent_cache'],ds,args.vae_checkpoint)
packets=Packets(args.canonical_dir,ds,'train')
train.resolve_conditioning(args,ds)
rows=ds.episodes
# 12 different effective batches. Disjoint paired scenes. Matched 6x16 task counts per split.
rng=random.Random(seed)
tasks=sorted({r['task'] for r in rows})
assert len(tasks)==6
batches=[[] for i in range(12)]
for j,task in enumerate(tasks):
    pairs=sorted({r['pair'] for r in rows if r['task']==task})
    assert len(pairs)==40
    rng.shuffle(pairs)
    for k,pair in enumerate(pairs[:32]):
        role=k//16
        ii=[i for i,r in enumerate(rows) if r['pair']==pair]
        assert len(ii)==2
        idx=sorted(ii,key=lambda i:rows[i]['source_episode_index'])[int((k+j)%2)]
        start=rng.randrange(max(1,rows[idx]['raw_length']-124))
        batches[role*6+(j+k%16)%6].append((idx,start))
assert all(len(x)==16 for x in batches)
for x in batches:rng.shuffle(x)
bids=[shard,shard+3,shard+6,shard+9]
plan=sum([batches[j] for j in bids],[])
loader=DataLoader(ds,batch_size=2,sampler=plan,num_workers=1,prefetch_factor=1,pin_memory=True,collate_fn=collate_windows)
it=iter(loader)
vae=load_wan22_vae(args,device=device);vae.dtype=torch.bfloat16
vae.model.to(dtype=vae.dtype);torch.nn.utils.convert_conv3d_weight_memory_format(vae.model,torch.channels_last_3d)
model=train.build_denoiser(args).to(device)
net=model.net;net.compact_time_conditioning=True;net.chunk_flash_attention=True;net.checkpoint_stride=1
attach(net,'full')
atlas=CanonicalMemory(net.vace.patch.out_features).to(device)
net.vace.atlas=atlas
path=Path((out/'checkpoint').read_text().strip())
state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
assert state['meta']['action_digest']==ds.action_digest
info=model.load_state_dict(state['model'],strict=False)
assert not info.unexpected_keys and set(info.missing_keys)<={'net.feat_rope.freqs_cos','net.feat_rope.freqs_sin'}
step=state['global_step'];del state
model.train().requires_grad_(False);atlas.requires_grad_(True)
params=dict(atlas.named_parameters());pp=list(params.values())
print('loaded',step,'views',int((atlas.quality>0).sum()),'shard',shard,flush=True)
prev=int(atlas.writes)
def grads(l,save):
    return torch.autograd.grad(l,pp,retain_graph=save,allow_unused=True)
def read():
    b=next(it); windows=b['windows']
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        vid=b['videos'].to(device).permute(0,4,1,2,3).contiguous(memory_format=torch.channels_last_3d)
        x=vae_encode(vae,vid,chunk_frames=8).contiguous()
        rgbd,mask=cached_render(vae,windows,device)
        net.vace.condition(rgbd,mask)
        cond=render_timeline(x,mask[:,0])
    packet,y=packets.window(windows,x.size(2),step,device)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        atlas.prepare(packet,mask,y,x)
        flow=model(x,cond,history_len=args.history_len)
        r,c=atlas.aux
    gr=grads(r,True);gc=grads(c,True);gf=grads(flow,False)
    atlas.signal=atlas.aux=atlas.recent=atlas.alpha=atlas.eye=atlas.pending=None
    return (gf,gr,gc),torch.stack([flow.detach(),r.detach(),c.detach()])
for num,bid in enumerate(bids):
    t=time.monotonic()
    accum=[[torch.zeros_like(p) for p in pp] for _ in range(3)]
    ls=0
    for micro in range(8):
        vectors,l=read()
        mask=[[x is not None for x in v]for v in vectors]
        if not micro:used=mask
        assert used==mask
        ls=ls+l/8
        for v,buf in zip(vectors,accum):
            for q,term in zip(v,buf):
                if q is not None:term.add_(q.detach(),alpha=.125)
        del vectors
    assert int(atlas.writes)==prev
    mats={}
    for group,keep in {'recon':[0,1],'corr':[0,2],'common':[0,1,2],'atlas':[]}.items():
        ids=[i for i in range(len(pp))if all(used[j][i]for j in keep)]
        m=torch.stack([torch.cat([vec[i].reshape(-1)for i in ids])for vec in accum]).double()
        g=m@m.T
        assert torch.isfinite(g).all() and all(g[i,i]>0 for i in keep)
        mats[group]=dict(gram=g.tolist(),layers=[list(params)[i] for i in ids])
    result=dict(step=step,bid=bid,role='calibration' if bid<6 else 'validation',matrices=mats,loss=ls.tolist(),
        windows=[(rows[i]['pair'],rows[i]['episode_index'],s)for i,s in batches[bid]],device=os.environ['CUDA_VISIBLE_DEVICES'],
        peak=torch.cuda.max_memory_reserved()//1048576,seconds=time.monotonic()-t)
    name=out/('batch_%02d.json'%bid)
    tmp=name.with_suffix('.partial')
    tmp.write_text(json.dumps(result,indent=1));tmp.replace(name)
    print(bid,ls.tolist(),mats['common']['gram'],result['peak'],result['seconds'],flush=True)
    if num==0:
        while not (out/'pilot_ok').exists():time.sleep(1)
