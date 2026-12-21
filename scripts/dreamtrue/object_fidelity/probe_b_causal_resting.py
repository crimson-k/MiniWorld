"""Withhold endogenous action evidence in a 32-dimensional object subspace.
The comparison branch re-renders the INITIAL command and keeps the same incoming
latent and KV history. The only tensor edited in the recipient is block 18's
output at its predicted object. No ground-truth trajectory, alternate roll-out
or object model is used. A paired negative control permutes channels in place.
"""
from probe_b_causal_xyedit import *
import probe_b_causal_xyedit as reg
from miniworld.dreamtrue import encode_render
class StopPrefix(Exception):pass
class Resting(Apply):
    def __init__(self,net):
        super().__init__(net)
        self.virtual=False
    def reset(self,n):
        cap=sys._getframe(1)
        r=cap.f_locals['r']
        assert r['episode_index']in (920083,920030,920180,920130,920234,920280,920133,920175,920034)
        super().reset(n)
        sc=cap.f_back.f_locals
        ctx=self.net.vace.context
        a=sc['batch']['render']
        still=a[:,:1].expand_as(a).contiguous().cuda()
        with torch.random.fork_rng(devices=[0]):
            s=encode_render(sc['vae'],still)
            self.net.vace.condition(*s)
            self.alt=self.net.vace.context
            self.net.vace.context=ctx
        assert self.alt.shape==ctx.shape
        self.w=(1.-torch.maximum(self.arm,self.arm[0:1])*6.).clamp_min(0)[:,:,None]
    def inlet(self,x):
        c=sys._getframe(1).f_locals
        ctx=self.net.vace.context
        self.virtual=True
        self.net.vace.context=self.alt
        try:
            self.net._window_forward(x,c['t'],*c['args'],**c['kwargs'])
            raise AssertionError("missing interception")
        except StopPrefix:pass
        finally:self.virtual=False;self.net.vace.context=ctx
    def hook(self,mod,inp,out):
        if not self.active:return
        h=out.reshape(-1,300,1152)
        x=h[self.ix]
        if self.virtual:
            self.held=x.detach()
            raise StopPrefix()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            support=self.segment(x,self.arm[self.k],self.t).float().sigmoid()
        with torch.autocast('cuda',enabled=False):
            mask=self.w[self.k]*((support-.15)/.7).clamp(0,1)[:,:,None]
            gap=(self.held.float()-x.float())*mask
            diff=(gap@self.U)@self.U.T
            if opt.random:diff=diff[...,self.perm]
            change=diff*(opt.sign*opt.gain)
            self.track[self.k,self.step,0]=change.norm(dim=(1,2))
            self.track[self.k,self.step,1]=x.float().norm(dim=(1,2))
            self.track[self.k,self.step,2]=gap.norm(dim=(1,2))
            self.track[self.k,self.step,3]=mask.sum((1,2))
            self.track[self.k,self.step,4]=self.t
            result=h.clone()
            result[self.ix]=(x.float()+change).to(x.dtype)
        return result.reshape_as(out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('sign',type=int,choices=(-1,1));p.add_argument('ids',nargs='+',type=int)
    p.add_argument('--random',action='store_true')
    p.add_argument('--gain',type=float,default=1.)
    opt=p.parse_args();opt.layer=18;opt.lo=1;opt.hi=24
    opt.start=0.;opt.stop=1.;opt.axis=2;opt.symmetric=True;opt.anchor=False
    opt.regressor='xyreg18';opt.predicted_support='xyloc18'
    reg.opt=opt
    replay(Resting,opt.tag,'train',opt.ids)
