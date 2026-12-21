"""Estimate per-token hidden directions for conditional velocity on frozen B.
Use only fit rollouts. Each token contributes [x_t, velocity, 1] and block residual
stream at that same step. Condition on x_t to exclude the trivial noise direction.
"""
from probe_b_causal_ref import *
from probe_b_split import sets
import torch.nn.functional as F
import sys
layers=(4,8,12,16,20,24,27)
def seq(z):return z[0].permute(1,2,3,0).reshape(-1,300,48)
class Active:
    def __init__(self,net):
        self.net=net
        self.active=False
        fn=net.forward_with_cache
        def catch(x,t,*args,**kwargs):
            self.active=False
            if kwargs['return_kv']:return fn(x,t,*args,**kwargs)
            sc=sys._getframe(1).f_locals
            start=kwargs['render_start']
            assert start==sc['win_sf']
            flags=sc['host_flags'][sc['step']]
            indices=[];frames=[];steps=[]
            for i in range(x.shape[2]):
                k=start+i
                if k==0 or not flags[k//2]:continue
                self.calls[k]+=1
                step=self.calls[k]
                if self.first<=step<=self.last:
                    indices.append(i);frames.append(k);steps.append(step-1)
            if not frames:return fn(x,t,*args,**kwargs)
            self.active=True
            self.ix=indices;self.k=frames;self.step=steps
            self.t=t[0,indices].float()
            self.inlet(x)
            v,kv=fn(x,t,*args,**kwargs)
            self.outlet(x,v)
            return v,kv
        net.forward_with_cache=catch
    def inlet(self,x):pass
    def outlet(self,x,v):pass
    def reset(self,n):
        self.row=sys._getframe(1).f_locals['r']
        assert n==count(self.row)
        self.calls=[0]*n
class Gather(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=1;self.last=24
        self.xx=torch.zeros(24,97,97,device='cuda')
        self.xy=torch.zeros(len(layers),24,97,1152,device='cuda')
        self.tmp={}
        def take(layer):
            def hook(module,inp,out):
                if self.active:self.tmp[layer]=out.reshape(-1,300,1152)[self.ix]
            return hook
        for idx,layer in enumerate(layers):net.blocks[layer-1].register_forward_hook(take(idx))
    @torch.autocast('cuda',enabled=False)
    def outlet(self,x,v):
        a=seq(x)[self.ix].float();b=seq(v)[self.ix].float()
        z=torch.cat((a,b,torch.ones_like(b[...,:1])),dim=-1)
        h=torch.stack([self.tmp[i] for i in range(len(layers))])
        # At most two frames lie in one chunk and share the same active round.
        for i in (0,1):
            ids=self.step[i::2]
            if not ids:continue
            assert len(set(ids))==len(ids)
            Z=z[i::2]
            self.xx[ids]+=Z.transpose(-2,-1)@Z
            self.xy[:,ids]+=Z.transpose(-2,-1)@h[:,i::2].float()
        self.tmp.clear()
    @torch.autocast('cuda',enabled=False)
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        path=K/(key(r)+'.npz')
        with np.load(path) as f:assert str(f['latent_hash'])==sha(y.half().contiguous().cpu().numpy().tobytes())
        assert torch.isfinite(self.xy).all()
        print("GATHER",key(r),time.monotonic()-self.start,int(self.xx[0,-1,-1]),torch.cuda.max_memory_reserved()/2**20)
        file=TMP/'fit'/(key(r)+'.pt')
        torch.save((self.xx.cpu(),self.xy.cpu()),file)
        self.xx.zero_();self.xy.zero_()
def solve(keys,name):
    x=y=None
    for k in keys:
        a,b=torch.load(TMP/'fit'/(k+'.pt'),weights_only=True)
        if x is None:x,y=a,b
        else:x.add_(a);y.add_(b)
    assert torch.equal(x[:,-1,-1],x[:1,-1,-1].expand(24))
    n=x[0,-1,-1]
    # Ridge on the velocity at fixed current noisy latent. No holdout motion labels.
    w=torch.linalg.solve(x.double()+n*.001*torch.eye(97,dtype=torch.float64),y.double()).float()
    print('basis',keys,'samples/round',n,'norm per channel',w[:,:,48:96].norm(dim=-1).mean(-1)[:,::6])
    assert torch.isfinite(w).all()
    torch.save(dict(keys=keys,layers=layers,w=w),OUT/(name+'.pt'))
if __name__=='__main__':
    tag=sys.argv[1]
    (TMP/'fit').mkdir(parents=True,exist_ok=True)
    ids=set(map(int,sys.argv[2:]))
    keys=sorted(key(r)for r in sets['fit']if r['episode_index'] in ids)
    assert len(keys)==len(ids)>0
    if tag=='collect':
        chosen={k for k in keys if not (TMP/'fit'/(k+'.pt')).exists()}
        b.Tap=Gather
        b.J=OUT/'base'
        if chosen: b.run('train',chosen,False)
    else:solve(keys,tag)
