"""Warm all random-start render windows without changing MiniWorld's sampler."""
import json, os, resource, shutil, sys, time
from pathlib import Path

if __name__ == "__main__" and "--no-thp" in sys.argv:
    # Avoid synchronous page compaction on the cache worker only.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_THP_DISABLE = 41
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    print("cache worker", os.getpid(), "THP disabled", flush=True)

import torch
import numpy as np
from miniworld.data.robotwin import RoboTwinDataset
from miniworld.dreamtrue import encode_render
from miniworld.render_cache import RenderCache, cached_render, publish, encode_missing, FRAMES
from miniworld.vae.codec import load_wan22_vae

def budget():
    return (next(int(l.split()[1])//1024 for l in open('/proc/meminfo') if l.startswith('MemAvailable:')),
            shutil.disk_usage('/dev/shm').free//2**20,torch.cuda.mem_get_info()[0]//2**20)

def load():
    p=Path(os.environ['data'])
    ds=RoboTwinDataset(p,p/'metadata_train.jsonl',p/'stat.json',(240,320),num_frames=FRAMES,randomize=True,pad_short=True)
    ds.render_root=Path(os.environ['dc'])/'frames_fk'
    cache=RenderCache(os.environ['MW_RENDER_CACHE'],ds,os.environ['VAE'])
    assert len(ds)==480
    v=load_wan22_vae({'vae_checkpoint':os.environ['VAE']},device=torch.device('cuda:0'))
    v.dtype=torch.bfloat16
    v.model.to(dtype=v.dtype)
    torch.nn.utils.convert_conv3d_weight_memory_format(v.model,torch.channels_last_3d)
    return ds,cache,v

def verify(ds,cache,vae):
    def get(i,s):
        row=ds.episodes[i]
        ids=np.minimum(s+np.arange(FRAMES),row['raw_length']-1)
        return cache.window(row,s,ids)
    i,j=11,312
    start=min(3,ds.episodes[i]['raw_length']-FRAMES)
    idx=[(i,start),(j,0)]
    def raw(i,s):
        row=ds.episodes[i]
        return torch.from_numpy(cache.raw(row,cache.directory(row))[s:s+FRAMES].copy())
    x=torch.stack([raw(*a) for a in idx]).cuda()
    ref=encode_render(vae,x,8)
    for n in range(2):
        batch=[get(*a) for a in idx]
        if n==0: batch[0]=(batch[0][0],x[0].cpu(),None)
        z,m=cached_render(vae,batch,'cuda')
        assert torch.equal(z,ref[0]) and torch.equal(m,ref[1]), (z-ref[0]).abs().max().item()
    batch=[get(*a) for a in idx]
    batch[1]=(batch[1][0],x[1].cpu(),None)
    z,m=cached_render(vae,batch,'cuda')
    assert torch.equal(z,ref[0]) and torch.equal(m,ref[1]), (z-ref[0]).abs().max().item()
    def bench(fn):
        torch.cuda.synchronize()
        start=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return time.perf_counter()-start
    hot=bench(lambda:cached_render(vae,[get(*a) for a in idx],'cuda'))
    cold=bench(lambda:encode_render(vae,x,8))
    print('verified exact two, one, zero misses; seconds batch=2 cold/hot',cold,hot,'MiB RAM/shm/GPU free',budget(),'peak RSS,VRAM',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, torch.cuda.max_memory_reserved()//2**20,flush=True)

def warm(ds,cache,vae):
    import hashlib
    total=0
    written=0
    t=time.monotonic()
    for k,row in enumerate(sorted(ds.episodes,key=lambda r:r['raw_length'])):
        n=max(1,row['raw_length']-FRAMES+1)
        d=cache.directory(row)
        name=row['task']+'__'+str(row['episode_index'])+'.npy'
        assert cache.manifest['actions'][name]==hashlib.sha256((ds.root/row['action']).read_bytes()).hexdigest()
        need=[i for i in range(n) if not (d/f'{i:05}.npy').exists()]
        if need:
            src=cache.raw(row,d)
            episode=torch.from_numpy(np.array(src)).cuda()
            for start in range(0,len(need),2):
                offsets=need[start:start+2]
                raw=torch.stack([episode[i:i+FRAMES] for i in offsets])
                z,_=encode_missing(vae,raw)
                codes=z[:len(offsets)].cpu().numpy()
                for i,a in zip(offsets,codes):
                    publish(d/f'{i:05}.npy',a)
                    written+=1
        total+=n
        if k%10==0 or k==len(ds.episodes)-1:
            print('episodes',k+1,'windows',total,'filled',written,'elapsed',round(time.monotonic()-t),flush=True)
            if shutil.disk_usage(cache.path).free<12*2**30:
                raise RuntimeError('Insufficient cache volume space')
    assert total==35032

def upcoming(ds, run, seed, first, limit=4000):
    """Mirror the original sampler and resume offset, without loading model tensors."""
    from torch.utils.data import RandomSampler
    from miniworld.render_cache import WindowSampler
    saved = torch.load(run / "last.pt", mmap=True, map_location="cpu", weights_only=True)
    assert saved["meta"]["action_digest"] == ds.action_digest
    assert saved["meta"].get("shared_window_seed", seed) == seed
    shuffle = saved["shuffle_seed"]
    first = max(first, saved["global_step"])
    del saved
    gen = torch.Generator()
    sampler = WindowSampler(RandomSampler(ds, generator=gen), ds.episodes, seed)
    per_epoch = len(ds) // 16
    for epoch in range(first // per_epoch, (limit + per_epoch - 1) // per_epoch):
        gen.manual_seed(shuffle + epoch)
        sampler.epoch = epoch
        for j, pair in enumerate(sampler):
            step = epoch * per_epoch + j // 16
            if first <= step < limit:
                yield step, pair


def scheduled(ds, cache, vae):
    """Prioritize the nearest upcoming unfilled renders across both runs."""
    import hashlib, re
    seed = int(os.environ["MW_WINDOW_SEED"])
    runs = [Path(os.environ[k]) for k in ("B", "C")]
    roots = [cache.directory(r) for r in ds.episodes]
    for row in ds.episodes:
        name = row["task"] + "__" + str(row["episode_index"]) + ".npy"
        assert cache.manifest["actions"][name] == hashlib.sha256((ds.root / row["action"]).read_bytes()).hexdigest()
    streams, position = [], []
    for run in runs:
        cfg = json.loads((run / "launch.json").read_text())
        assert cfg["dataset"] == str(ds.root) and cfg["global_batch"] == 16
        assert cfg.get("shared_window_seed", seed) == seed
        # A running job may be about to switch. Use its last complete log entry
        # as the initial lower bound. Later, only the explicit cursor is needed.
        steps = re.findall(r"\[Train\].*?global_step=(\d+)", (run / "train.log").read_text())
        first = int(steps[-1])
        streams.append(iter(upcoming(ds, run, seed, first)))
        position.append(first)
    heads = [next(it, None) for it in streams]
    print("ordered warmup", seed, "initial B,C", position, flush=True)
    t = time.monotonic()
    written = 0
    while any(heads):
        for i, run in enumerate(runs):
            cursor = run / "render_cursor"
            if cursor.is_file():
                position[i] = max(position[i], int(cursor.read_text()))
        todo = {}
        while len(todo) < 2 and any(heads):
            i = min((i for i,h in enumerate(heads) if h), key=lambda i: heads[i][0]-position[i])
            step, (idx, start) = heads[i]
            heads[i] = next(streams[i], None)
            path = roots[idx] / f"{start:05}.npy"
            if step < position[i] or path in todo or path.is_file():
                continue
            row = ds.episodes[idx]
            arr = cache.raw(row, roots[idx])
            ids = np.minimum(start + np.arange(FRAMES), len(arr)-1)
            todo[path] = arr[ids]
        if not todo:
            break
        raw = torch.from_numpy(np.stack(list(todo.values()))).cuda()
        z, _ = encode_missing(vae, raw)
        for path, code in zip(todo, z.float().cpu().numpy()):
            publish(path, code)
        written += len(todo)
        if written in (2, 20) or written % 100 == 0:
            print("filled", written, "B,C completed", position, "next", [h[0] if h else None for h in heads],
                  "elapsed", round(time.monotonic()-t,1), "budget", budget(), flush=True)
            if shutil.disk_usage(cache.path).free < 12*2**30:
                raise RuntimeError("Insufficient cache volume space")
        if "--probe" in sys.argv:
            break
    print("scheduled warmup finished", written, flush=True)


if __name__=='__main__':
    free=budget()
    print('initial MiB RAM/shm/GPU',free,flush=True)
    assert free[0]>10000 and free[1]>1024 and free[2]>12000
    ds,cache,v=load()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        verify(ds,cache,v)
        if '--scheduled' in sys.argv:
            scheduled(ds,cache,v)
        elif '--warm' in sys.argv:
            warm(ds,cache,v)
