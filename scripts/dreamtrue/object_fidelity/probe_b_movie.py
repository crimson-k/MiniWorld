"""B4000: reconstruct archived seed-42 training movies for labels, or run an independent noise draw on held-out commands."""
from probe_b_motion import *
import probe_b_motion as m
from probe_b_observe import reader,load_model,observe
from common import video_write
import fcntl
os.environ['MW_EVAL_MMAP']='1'
root=Path(os.environ['new'])
split,phase=sys.argv[1:3]
alternate=split=='test'
pool=rows(split)
subset=[r for r in pool if not alternate or r['source_episode_index']>=920000]
assert len(subset)==(60 if alternate else 480)
dest=root/('seed43' if alternate else 'seed42')
dest.mkdir(parents=True,exist_ok=True)
m.J=root
m.K=dest
if alternate:
    main=m.sample.main
    def changed_seed():
        sys.argv[sys.argv.index('--seed')+1]='43'
        main()
    m.sample.main=changed_seed
class Work:
    def __init__(self):
        self.idx={key(r):i for i,r in enumerate(pool)}
        self.lock=(dest/'pool.lock').open('a+b')
        self.pending=None
    def __contains__(self,k):
        if self.pending is not None:
            assert (dest/(self.pending+'.npz')).exists()
            fcntl.lockf(self.lock,fcntl.LOCK_UN,1,self.idx[self.pending])
            self.pending=None
        if k not in allowed or (dest/(k+'.npz')).exists():return False
        try:fcntl.lockf(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB,1,self.idx[k])
        except BlockingIOError:return False
        if (dest/(k+'.npz')).exists():
            fcntl.lockf(self.lock,fcntl.LOCK_UN,1,self.idx[k]);return False
        self.pending=k
        return True
    def __iter__(self):return iter([] if self.pending is None else [self.pending])
class Record(Tap):
    def __init__(self,net):
        if alternate or phase=="verify":super().__init__(net)
    def reset(self,n):
        if alternate or phase=="verify":super().reset(n)
    def seal(self,row,y,rgb):
        k=key(row)
        digest=sha(y.half().contiguous().cpu().numpy().tobytes())
        with np.load(K/(k+'.npz')) as f:
            if 'latent_hash' in f:
                assert (digest!=str(f['latent_hash']))==alternate,(k,digest)
            else:
                assert phase=='verify' and k=='dump_bin_bigbin__305'
                assert np.array_equal(flat(y).half().cpu().numpy(),f['clean'])
                assert np.array_equal(self.feats[:,:,1:].cpu().numpy(),f['features'])
                assert np.array_equal(self.noisy[:,1:].cpu().numpy(),f['noisy'])
        raw=(((rgb[0].permute(1,2,3,0).clamp(-1,1)+1)*127.5).to(torch.uint8)).cpu().numpy()[...,::-1].copy()
        movie=dest/(k+'.mp4')
        if not movie.exists():video_write(movie,raw)
        with torch.random.fork_rng(devices=[0]),torch.autocast('cuda',enabled=False):
            if not hasattr(self,'loc'):
                self.loc=reader()
                self.model=load_model('visible_7200')
            position=observe(row,self.loc,self.model,movie)[0]
        assert np.isfinite(position).all() and position.shape==(len(raw),3)
        packet=dict(video=position,latent_hash=digest,source_sha=sha(movie.read_bytes()))
        if alternate:
            assert set(self.n[1:])=={24}
            packet.update(features=self.feats[:,:,1:].cpu().numpy(),noisy=self.noisy[:,1:].cpu().numpy(),clean=flat(y).half().cpu().numpy())
        tmp=dest/(k+'.tmp')
        with tmp.open('wb') as fp:np.savez(fp,**packet)
        tmp.replace(dest/(k+'.npz'))
        print('MEASURED',k,len(raw),round(time.monotonic()-self.start,2),torch.cuda.max_memory_reserved()//1048576,flush=True)
m.Tap=Record
if phase in ('pilot','verify'):
    allowed={key(sorted(subset,key=count,reverse=True)[int(sys.argv[3])])}
else:allowed=set(map(key,subset))
if any(not (dest/(k+'.npz')).exists() for k in allowed):run(split,Work(),True)

