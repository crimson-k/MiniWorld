"""Estimate motion-sensitive channel subspaces on B's fit trajectories.
Compute both displacements at the SAME x_t without changing B's trajectory.
Fit labels weight statistics only. No held-out or development frame is read.
"""
from probe_b_causal_basis import *
from probe_b_targets import gt
from common import K as intrinsics
import argparse

stages=(6,12,18,24)
class Intercept(Exception):pass

def affected(r,n):
    delta,origin,vis,_=gt(r)
    p=np.r_[origin[None],origin[None]+delta[:,:3]]
    pr=p@intrinsics.T
    uv=pr[:,:2]/pr[:,2:3].clip(.15)
    i,j=np.mgrid[0:15,0:20]
    px=np.stack((j*16+8,i*16+8),-1).reshape(1,300,2)
    obj=np.exp(-np.sum((px-uv[:,None])**2,-1)/(2*17**2))
    obj*=np.r_[True,vis][:,None]
    arm=torch.tensor((robot(r,range(length(r)))[...,3]>0).astype('f'),device='cuda')
    arm=F.avg_pool2d(arm[:,None],16,16).reshape(-1,300)
    arm=torch.cat([arm[:1],arm[1:].reshape(-1,4,300).mean(1)])
    assert len(arm)==len(obj)==n
    w=torch.tensor(obj,device='cuda',dtype=torch.float32)
    obj=w*(1.-arm*4).clamp(0,1)
    mech=arm*(1-w)
    bg=(1-arm*4).clamp(0,1)*(1-w*4).clamp(0,1)
    return torch.stack((obj,mech,bg))

class Collect(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=1;self.last=24
        self.take=False
        for i,layer in enumerate(stages):
            net.blocks[layer-1].register_forward_hook(self.capture(i))
    def reset(self,n):
        r=self.row=sys._getframe(1).f_locals['r']
        assert key(r) in set(map(key,sets['fit']))
        self.calls=[0]*n
        ctx=self.net.vace.context
        orig=ctx.reshape(1,-1,15,20,1152)
        assert orig.shape[1]>=n
        self.ctx=[]
        for side in (1,-1):
            shifted=torch.roll(orig,side,3)
            k=0 if side>0 else -1
            shifted[:,:,:,k]=orig[:,:,:,k]
            self.ctx.append(shifted.reshape_as(ctx))
        self.weights=affected(r,n)
        self.stats=torch.zeros(len(stages),3,1152,1152,device='cuda')
        self.num=self.weights.new_zeros((3,))
        self.clean=ctx
    def inlet(self,x):
        caller=sys._getframe(1).f_locals
        if caller['sc']['step']%6!=2:return
        self.take=True
        self.tmp={}
        mask=(torch.as_tensor(self.k,device='cuda')>len(self.calls)*.23)
        self.w=(self.weights[:,self.k]*mask[None,:,None]).reshape(3,-1)
        self.num+=self.w.sum(1)
        try:
            for k,ctx in enumerate(self.ctx):
                self.kth=k
                self.net.vace.context=ctx
                try:
                    self.net._window_forward(x,caller['t'],*caller['args'],**caller['kwargs'])
                    raise AssertionError('No counterfactual captured')
                except Intercept:pass
        finally:
            self.net.vace.context=self.clean
            self.take=False
            self.tmp.clear()
    def capture(self,i):
        def hook(mod,args,out):
            if not self.take:return
            h=out.reshape(-1,300,1152)[self.ix].reshape(-1,1152)
            if self.kth==0:self.tmp[i]=h
            else:
                with torch.autocast('cuda',enabled=False):
                    d=(self.tmp.pop(i).float()-h.float())*.5
                    for q,w in enumerate(self.w):
                        self.stats[i,q].addmm_(d.T,d*w[:,None])
            if i+1==len(stages):raise Intercept()
        return hook
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        code=sha(y.half().contiguous().cpu().numpy().tobytes())
        with np.load(K/(key(r)+'.npz')) as f:assert str(f['latent_hash'])==code
        s=self.stats/self.num[None,:,None,None].clamp_min(1)
        assert torch.isfinite(s).all()
        power=s.diagonal(dim1=-2,dim2=-1).sum(-1)
        np.savez(OUT/opt.tag/(key(r)+'.npz'),stats=s.cpu().numpy(),num=self.num.cpu().numpy(),layers=stages,sha=code)
        print('CHANNELS',key(r),power.cpu().numpy().round(2).tolist(),time.monotonic()-self.start,torch.cuda.max_memory_reserved()//1048576,flush=True)

def fit(tag,ids):
    # Trace weighting gives every fit trajectory the same mass independently
    # of its length and number of visible pixels. Estimate covariance of the
    # commanded spatial change separately near the target and on the robot.
    root=OUT/tag;records=[]
    cov=[]
    for r in sets['fit']:
        if r['episode_index'] not in ids:continue
        path=root/(key(r)+'.npz')
        assert path.exists(),path
        with np.load(path) as f:
            assert tuple(f['layers'])==stages
            s=torch.from_numpy(f['stats'])
            cov.append(s/s.diagonal(dim1=-2,dim2=-1).sum(-1)[:,:,None,None].clamp_min(1e-9))
            records.append(key(r))
    assert len(records)==len(ids)
    bank={}
    for j,layer in enumerate(stages):
        obj,arm,bg=torch.stack(cov).mean(0)[j].double()
        # Also test a basis with dominant arm-response modes projected out.
        for drop in [0,16,64]:
            if drop:
                u=torch.linalg.eigh(arm)[1][:,-drop:]
                P=torch.eye(1152,dtype=torch.float64)-u@u.T
                covar=P@obj@P
            else:covar=obj
            vals,vec=torch.linalg.eigh(covar)
            v=vec.flip(1)[:,:256]
            bank[(layer,drop)]=v.float().contiguous()
            def ratio(q,k):
                U=v[:,:k]
                return round(float(((q@U)*U).sum()/q.trace()),4)
            print(layer,drop,[(k,ratio(obj,k),ratio(arm,k),ratio(bg,k)) for k in (8,32,128)])
    dest=OUT/(tag+'.pt')
    assert not dest.exists()
    torch.save(dict(layers=stages,weights=bank,keys=records),dest)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('ids',nargs='+',type=int)
    a.add_argument('--fit',action='store_true');opt=a.parse_args()
    ids=set(opt.ids)
    assert ids<=set(r['episode_index'] for r in sets['fit'])
    if opt.fit:fit(opt.tag,ids)
    else:
        b.J=OUT/opt.tag;b.J.mkdir(exist_ok=True)
        b.Tap=Collect
        pool=selected('train',ids,opt.tag)
        if pool:b.run('train',pool,False)
