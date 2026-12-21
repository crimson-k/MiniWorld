"""Fit-only teacher forcing of a hidden-state response. Store no held-out frames.
Perturb the condition embedding separately while the real B stream is untouched.
Per-token targets are the two 32-d responses for +/-12 horizontal pixels.
Only training-trajectory labels contribute object weighting; no labels at test.
"""
from probe_b_causal_channels import Active, affected, Intercept
from probe_b_causal_basis import *
import argparse
from pathlib import Path
from torch import nn
def basis():
    bank=torch.load(OUT/'mediator12.pt',weights_only=True,map_location='cpu')
    assert set(bank['keys'])<=set(map(key,sets['fit']))
    return bank['weights'][24,0][:,:32].float().cuda().contiguous()
class Expert(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=1;self.last=24;self.U=basis()
        net.blocks[23].register_forward_hook(self.capture)
    def reset(self,n):
        self.calls=[0]*n
        r=sys._getframe(1).f_locals['r']
        assert key(r) in set(map(key,sets['fit']))
        ctx=self.net.vace.context
        a=ctx.reshape(1,-1,15,20,1152)
        assert a.shape[1]>=n
        self.ctx=[]
        for side in (1,-1):
            v=torch.roll(a,side,3)
            idx=0 if side>0 else -1
            v[:,:,:,idx]=a[:,:,:,idx]
            self.ctx.append((a+(v-a)*.75).reshape_as(ctx))
        self.w=affected(r,n)[0]
        arm=torch.tensor((robot(r,range(length(r)))[...,3]>0).astype('f'),device='cuda')
        arm=F.avg_pool2d(arm[:,None],16,16).reshape(-1,300)
        self.arm=torch.cat([arm[:1],arm[1:].reshape(-1,4,300).mean(1)])
        self.reg=False;self.snap=[];self.take=False
    def inlet(self,x):
        a=sys._getframe(1).f_locals
        self.take=a['sc']['step']%6==2
        if not self.take:return
        self.reg=True;self.g=[]
        ctx=self.net.vace.context
        try:
            for alt in self.ctx:
                self.net.vace.context=alt
                try:
                    self.net._window_forward(x,a['t'],*a['args'],**a['kwargs'])
                    raise AssertionError('Absent hidden state')
                except Intercept:pass
        finally:
            self.net.vace.context=ctx;self.reg=False
    @torch.autocast('cuda',enabled=False)
    def capture(self,m,inp,out):
        if not self.active or not self.take:return
        h=out.reshape(-1,300,1152)[self.ix]
        if self.reg:
            self.g.append(h)
            raise Intercept()
        r=torch.stack([(v.float()-h.float())@self.U for v in self.g],2).flatten(2)
        self.snap.append((h.bfloat16(),r.bfloat16(),self.w[self.k],self.arm[self.k],self.t))
        self.g=[];self.take=False
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        code=sha(y.half().contiguous().cpu().numpy().tobytes())
        with np.load(K/(key(r)+'.npz')) as f:assert str(f['latent_hash'])==code
        h,d,w,a,t=[torch.cat(s).cpu() for s in zip(*self.snap)]
        assert len(h)==4*(len(self.calls)-1)
        assert torch.isfinite(d).all()
        dest=TMP/'delta24'/(key(r)+'.pt')
        dest.parent.mkdir(exist_ok=True,parents=True)
        torch.save(dict(h=h,d=d,w=w,a=a,t=t,code=code,key=key(r)),dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
        print('ACT',key(r),len(h),float(w.sum()),d.float().std().item(),t.min().item(),t.max().item(),round(time.monotonic()-self.start,1),torch.cuda.max_memory_reserved()//1048576)
        self.snap.clear()
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('ids',nargs='+',type=int);opt=a.parse_args()
    assert set(opt.ids)<=set(r['episode_index'] for r in sets['fit'])
    pick={key(r)for r in sets['fit']if r['episode_index'] in opt.ids and not(TMP/'delta24'/(key(r)+'.pt')).exists()}
    if pick:
        b.J=OUT/'delta24';b.J.mkdir(exist_ok=True)
        b.Tap=Expert
        b.run('train',pick,False)

