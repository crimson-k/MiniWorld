"""Manipulate B with first-pass 24th block features and a frozen readout.
The network may use its own command-derived silhouette, never a measured pose.
No replacement control input, second DiT call or second latent is needed.
The spatial mask can come from an earlier unmodified B replay, or frame 0 only.
"""
from probe_b_causal_response import Response,basis
from probe_b_causal_basis import *
from probe_b_causal_exchange import window
import argparse
class Apply(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=opt.lo;self.last=opt.hi;self.U=basis()
        with torch.random.fork_rng(devices=[0]):
            model=torch.load(OUT/'delta24'/(opt.regressor+'.pt'),map_location='cpu',weights_only=True)
            assert set(model['fit']+model['valid']) <= set(r['episode_index'] for r in sets['fit'])
            self.reg=Response(mode=model['mode'])
            self.reg.load_state_dict(model['weights'],strict=True)
            self.reg.requires_grad_(False).eval().cuda().to(memory_format=torch.channels_last)
            if opt.predicted_support:
                from probe_b_causal_support import Support
                state=torch.load(OUT/'delta24'/(opt.predicted_support+'.pt'),map_location='cpu',weights_only=True)
                assert set(state['fit']+state['valid'])<=set(r['episode_index']for r in sets['fit'])
                self.segment=Support()
                self.segment.load_state_dict(state['model'],strict=True)
                self.segment.requires_grad_(False).eval().cuda().to(memory_format=torch.channels_last)
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        net.blocks[23].register_forward_hook(self.hook)
    def reset(self,n):
        self.calls=[0]*n
        r=self.row=sys._getframe(1).f_locals['r']
        assert key(r) not in {key(s) for s in sets['fit']}
        if opt.predicted_support:
            # No prior unedited rollout or localization metadata. All RGB comes
            # from the given image. Hand exclusion uses only the command stream.
            arm=torch.tensor((robot(r,range(length(r)))[...,3]>0).astype('f'),device='cuda')
            pool=F.avg_pool2d(arm[:,None],16,16)[:,0]
            hand=torch.cat([pool[:1],pool[1:].reshape(-1,4,15,20).mean(1)])
            assert len(hand)==n
            base=torch.ones_like(hand)
        else:
            base,hand=window(r,'base')
        if opt.anchor:base=base[:1].expand_as(base)
        self.arm=hand.reshape(n,300)
        t=torch.arange(n,device='cuda')*4
        ramp=((t-length(r)*opt.start)/30).clamp(0,1)
        if opt.stop<1:ramp=ramp*(t<length(r)*opt.stop)
        field=F.max_pool2d(base[:,None],3,1,1)[:,0]
        # Same guard as the full teacher. The actual command is never changed.
        q=hand+(torch.roll(hand,opt.sign,2)-hand)*(.75*ramp)[:,None,None]
        if opt.symmetric:
            other=hand+(torch.roll(hand,-opt.sign,2)-hand)*(.75*ramp)[:,None,None]
            q=torch.maximum(q,other)
        keep=(1-torch.maximum(hand,q*.25)*6).clamp_min(0)
        self.w=(field*keep*ramp[:,None,None]).view(n,300,1)
        self.track=torch.zeros((n,24,5),device='cuda')
    def hook(self,m,inp,out):
        if not self.active:return
        h=out.reshape(-1,300,1152)
        x=h[self.ix]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y=self.reg(x,self.arm[self.k],self.t)
            w=self.w[self.k]
            if opt.predicted_support:
                visibility=self.segment(x,self.arm[self.k],self.t).sigmoid()
                w=w*((visibility-.15)/.7).clamp(0,1)[:,:,None]
        with torch.autocast('cuda',enabled=False):
            p,n=y.float().chunk(2,-1)
            if opt.odd:d=(p-n)*(.5*opt.sign)
            else:d=p if opt.sign>0 else n
            change=(d@self.U.T)*(opt.gain*w)
        if opt.random:change=change[...,self.perm]
        self.track[self.k,self.step,0]=change.norm(dim=(1,2))
        self.track[self.k,self.step,1]=x.float().norm(dim=(1,2))
        self.track[self.k,self.step,3]=w.sum((1,2))
        self.track[self.k,self.step,4]=self.t
        updated=h.clone()
        updated[self.ix]=(x.float()+change).to(x.dtype)
        return updated.reshape_as(out)
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        if opt.gain==0:
            with np.load(OUT/'base'/(key(r)+'.npz')) as f:
                assert sha(y.half().contiguous().cpu().numpy().tobytes())==str(f['code'])
            print('NO-OP MATCH',key(r))
        save(r,opt.tag,y,rgb,track=self.track[1:,self.first-1:self.last].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print('MOTION',key(r),round(time.monotonic()-self.start,2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',nargs='+',type=int)
    a.add_argument('--regressor',required=True)
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--gain',type=float,default=1.)
    a.add_argument('--start',type=float,default=.4);a.add_argument('--stop',type=float,default=1.)
    a.add_argument('--random',action='store_true')
    a.add_argument('--odd',action='store_true')
    a.add_argument('--predicted-support')
    a.add_argument('--symmetric',action='store_true')
    a.add_argument('--anchor',action='store_true')
    opt=a.parse_args()
    replay(Apply,opt.tag,opt.split,opt.ids)