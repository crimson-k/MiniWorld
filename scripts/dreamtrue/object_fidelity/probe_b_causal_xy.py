"""Fit-only teacher forcing of a hidden-state response. Store no held-out frames.
Perturb the condition embedding separately while the real B stream is untouched.
Two signed 32-d coefficients for horizontal and vertical offsets; neither an
original observation nor an altered command is used to update the B rollout.
Only training-trajectory labels contribute object weighting; no labels at test.
"""
from probe_b_causal_channels import Active, affected, Intercept
from probe_b_causal_basis import *
import argparse
from pathlib import Path
from torch import nn
def basis(layer):
    bank=torch.load(OUT/'mediator12.pt',weights_only=True,map_location='cpu')
    assert set(bank['keys'])<=set(map(key,sets['fit']))
    return bank['weights'][layer,0][:,:32].float().cuda().contiguous()
class XY(Active):
    # Empirical two-axis command-transfer derivatives measured at a fixed noise
    # realization. We only need projected changes from four virtual branches.
    layers=(18,24)
    def __init__(self,net):
        super().__init__(net)
        self.first=1;self.last=24
        self.U={l:basis(l) for l in self.layers}
        for l in self.layers:
            net.blocks[l-1].register_forward_hook(self.capture(l))
    def reset(self,n):
        self.calls=[0]*n
        r=sys._getframe(1).f_locals['r']
        assert key(r) in set(map(key,sets['fit']))
        ctx=self.net.vace.context
        a=ctx.reshape(1,-1,15,20,1152)
        assert a.shape[1]>=n
        self.ctx=[]
        for axis in (3,2):
            for side in (1,-1):
                v=torch.roll(a,side,axis)
                idx=0 if side>0 else -1
                v.select(axis,idx).copy_(a.select(axis,idx))
                self.ctx.append((a+(v-a)*.75).reshape_as(ctx))
        self.w=affected(r,n)[0]
        arm=torch.tensor((robot(r,range(length(r)))[...,3]>0).astype('f'),device='cuda')
        arm=F.avg_pool2d(arm[:,None],16,16).reshape(-1,300)
        self.arm=torch.cat([arm[:1],arm[1:].reshape(-1,4,300).mean(1)])
        self.reg=False;self.snap={l:[]for l in self.layers};self.take=False
    def inlet(self,x):
        a=sys._getframe(1).f_locals
        self.take=a['sc']['step']%6==2
        if not self.take:return
        self.reg=True;self.g={l:[] for l in self.layers}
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
    def capture(self,l):
        @torch.autocast('cuda',enabled=False)
        def tapped(m,inp,out):
            if not self.active or not self.take:return
            h=out.reshape(-1,300,1152)[self.ix]
            if self.reg:
                self.g[l].append(h.float()@self.U[l])
                if l==24:raise Intercept()
                return
            xp,xm,yp,ym=self.g[l]
            d=torch.cat([xp-xm,yp-ym],-1)*.5
            self.snap[l].append((h.bfloat16(),d.bfloat16(),self.w[self.k],self.arm[self.k],self.t))
            self.g[l]=[]
            if l==24:self.take=False
        return tapped
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        code=sha(y.half().contiguous().cpu().numpy().tobytes())
        with np.load(K/(key(r)+'.npz')) as f:assert str(f['latent_hash'])==code
        for l in self.layers:
            h,d,w,a,t=[torch.cat(s).cpu() for s in zip(*self.snap[l])]
            assert len(h)==4*(len(self.calls)-1)
            assert torch.isfinite(d).all()
            dest=TMP/('xy'+str(l))/(key(r)+'.pt')
            dest.parent.mkdir(exist_ok=True,parents=True)
            if l==24 and (TMP/'delta24'/dest.name).is_file():
                original=torch.load(TMP/'delta24'/dest.name,weights_only=True,mmap=True)
                assert torch.equal(original['h'],h) and torch.equal(original['a'],a)
                xp,xm=original['d'].float().chunk(2,-1)
                frac=(d[:,:,:32].float()-(xp-xm)*.5).norm()/d[:,:,:32].float().norm().clamp_min(1.)
                print('CHECK24',key(r),round(float(frac),6))
                assert frac<.025
            data=dict(h=h,d=d,w=w,a=a,t=t,code=code,key=key(r))
            torch.save(data,dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
            print('ACT',l,key(r),len(h),d.float().std().item(),round(time.monotonic()-self.start,1),torch.cuda.max_memory_reserved()//1048576)
            self.snap[l].clear()
        print('SAVED',key(r))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('ids',nargs='+',type=int);opt=a.parse_args()
    assert set(opt.ids)<=set(r['episode_index'] for r in sets['fit'])
    pick={key(r)for r in sets['fit']if r['episode_index'] in opt.ids and not(TMP/'xy24'/(key(r)+'.pt')).exists()}
    if pick:
        b.J=OUT/'xy';b.J.mkdir(exist_ok=True)
        b.Tap=XY
        b.run('train',pick,False)

