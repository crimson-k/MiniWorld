"""Frozen B rollout. No object labels, pose caches or test GT motion are loaded here."""
from pathlib import Path
import os,sys,json,time,hashlib
import torch,numpy as np
from miniworld import sample
J=Path(os.environ['job']); K=Path(os.environ['calc']); D=Path(os.environ['data'])
B=Path(os.environ['out'])/'4000step/B'
def key(r):return r['task']+'__'+str(r['episode_index'])
def count(r):return 1+(r['raw_length']-1)//4
def rows(split):return list(map(json.loads,(D/f'metadata_{split}.jsonl').read_text().splitlines()))
def sha(s):return hashlib.sha256(s).hexdigest()
rounds=[1,4,8,12,16,20,24]; layers=[4,8,12,16,20,24,28]
def reduce(x):
    # Every token contributes. 15 x 20 -> 5 x 5, fixed spatial bins + global channel mean.
    t,h,w,c=x.shape
    assert (h,w)==(15,20)
    mean=x.float().mean((1,2))
    local=x.reshape(t,5,3,5,4,c).float().mean((2,4))
    if c==1152:
        # Same orthonormal channel sketch for every layer, independent of test labels.
        local=local@proj
    return torch.cat((mean,local.flatten(1)),1)
def flat(z):
    return reduce(z[0].permute(1,2,3,0))
class Tap:
    def __init__(self,net):
        self.on=False
        f=net.forward_with_cache
        def catch(x,t,*a,**kw):
            self.on=False
            if not kw.get('return_kv',False):
                start=kw['render_start']; idx=[]
                # Windows include pinned, not-yet-started and finished chunks.
                # Read the sampler's CPU update mask. Never count a zero-dt forward.
                scope=sys._getframe(1).f_locals
                flags=scope['host_flags'][scope['step']]
                assert start==scope['win_sf']
                for i in range(x.shape[2]):
                    k=start+i
                    if not k or not flags[k//2]:continue
                    self.n[k]+=1
                    if self.n[k] in rounds:
                        idx.append((i,k,rounds.index(self.n[k])))
                if idx:
                    self.on=True;self.i=[i for i,k,j in idx];self.k=[k for i,k,j in idx];self.j=[j for i,k,j in idx]
                    self.noisy[self.j,self.k]=flat(x[:,:,self.i]).half()
                    self.time[self.j,self.k]=t[0,self.i].float()
            return f(x,t,*a,**kw)
        net.forward_with_cache=catch
        def hook(j):
            def read(module,inputs,out):
                if self.on:
                    z=out[0] if isinstance(out,tuple) else out
                    q=z.reshape(-1,15,20,1152)[self.i]
                    self.feats[j,self.j,self.k]=reduce(q).half()
            return read
        for j,k in enumerate(layers):net.blocks[k-1].register_forward_hook(hook(j))
    def reset(self,n):
        self.n=[0]*n
        self.feats=torch.zeros((7,7,n,1152+25*32),device='cuda',dtype=torch.half)
        self.noisy=torch.zeros((7,n,48*26),device='cuda',dtype=torch.half)
        self.time=torch.zeros(7,n,device='cuda')
    def seal(self,row,y,rgb):
        assert set(self.n[1:])=={24},self.n
        t=self.time[:,1:].cpu().numpy()
        assert np.all(np.diff(t,axis=0)<0) and np.ptp(t,axis=1).max()<.001,t
        out=dict(latent_hash=sha(y.half().contiguous().cpu().numpy().tobytes()),features=self.feats[:,:,1:].cpu().numpy(),noisy=self.noisy[:,1:].cpu().numpy(),clean=flat(y).half().cpu().numpy(),t=t[:,0],levels=rounds,layers=layers)
        assert all(np.isfinite(o).all() for o in out.values() if not isinstance(o,str))
        if rgb is not None:
            raw=(((rgb[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).to(torch.uint8)).cpu().numpy()[...,::-1].copy()
            out['raw_hash']=sha(raw.tobytes())
        stem=key(row)
        tmp=K/(stem+'.part'+str(os.getpid()))
        with tmp.open('wb') as fp:np.savez(fp,**out)
        tmp.replace(K/(stem+'.npz'))
        print('PROBE_OK',stem,len(self.n),out.get('raw_hash'),round(time.monotonic()-self.start,2),torch.cuda.max_memory_reserved()//1048576,out['t'],flush=True)
def run(split,selected,decode):
    global proj
    launch=json.loads((B/'launch.json').read_text())
    args=launch['args'][3:].copy()
    assert launch['group']=='B' and launch['step']==4000 and args[args.index('--seed')+1]=='42'
    pool=rows(split)
    def put(opt,v):args[args.index('--'+opt)+1]=str(v)
    put('sample_dir',J/('train_taps' if split=='train' else 'test_taps'))
    put('dataset_metadata_path',D/('metadata_'+split+'.jsonl'));put('sample_num_videos',len(pool))
    if split=='train':args+=['--appearance_train_pairs']
    args+=['--benchmark_no_save']
    sys.argv=['sample']+args
    torch.set_num_threads(1)
    proj=torch.linalg.qr(torch.randn((1152,32),generator=torch.Generator().manual_seed(133)))[0].cuda()
    orig=sample.build_denoiser
    ctx={}
    def loader(dataset,**kwargs):
        assert [key(r) for r in dataset.episodes]==[key(r) for r in pool]
        for i,r in enumerate(pool):
            if key(r) in selected:
                ctx['idx']=i
                yield torch.utils.data.default_collate([dataset[i]])
    def build(*a,**kw):
        model=orig(*a,**kw)
        generate=model.generate_eval_latents_streaming
        def capture(z,cond,**opts):
            i=ctx['idx'];r=pool[i]
            if not 'tap' in ctx:ctx['tap']=Tap(model.net)
            tap=ctx['tap'];tap.start=time.monotonic()
            for j in range(ctx.get('prev',-1)+1,i):
                torch.randn(1,z.shape[1],count(pool[j]),*z.shape[-2:],device=z.device,dtype=z.dtype)
            ctx['prev']=i
            assert z.shape[2]==count(r)
            tap.reset(count(r))
            if not decode:opts['stream_decoder']=None
            res=generate(z,cond,**opts)
            y,rgb=res if decode else (res,None)
            tap.seal(r,y,rgb)
            return y,rgb
        model.generate_eval_latents_streaming=capture
        return model
    sample.build_denoiser=build
    sample.DataLoader=loader
    sample.main()
    assert all((K/(k+'.npz')).exists()for k in selected)
if __name__=='__main__':
    split=sys.argv[1];pool=rows(split)
    if sys.argv[2]=='pilot':
        pick={key(max(pool,key=count))}
    elif sys.argv[2]=='verify':
        pick={key(r) for r in pool if r['source_episode_index']==920190}
    else:pick=set(json.loads((J/(sys.argv[2]+'.json')).read_text()))
    assert pick
    run(split,pick,'--decode' in sys.argv)

