"""Local DiT attention intervention. Compare selected heads with a change
in relative query-key position across time (common shift within each frame),
with the same causal mask, FK injection, KV cache, seed and decoding as B.
"""
from probe_b_causal_space import *
from miniworld.miniworld import rotate_half
class Drift(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=opt.lo;self.last=opt.hi
        self.sel={}
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        for item in opt.at:
            pieces=item.split(':')
            layer=int(pieces[0])
            heads=list(range(16)) if len(pieces)==1 else list(map(int,pieces[1].split(',')))
            assert len(heads)>0 and layer not in self.sel
            self.sel[layer]=heads
            a=net.blocks[layer-1].attn
            if opt.mode=='drift':
                a.register_forward_hook(self.correct(layer),with_kwargs=True)
            else:
                a.proj.register_forward_pre_hook(self.steer(layer))
    def reset(self,n):
        self.row=r=sys._getframe(1).f_locals['r']
        self.calls=[0]*n
        roi,guard=region(r)
        if opt.anchor:
            # Only the predicted object support on the first decoded frame.
            # The FK arm exclusion is recomputed at every instant from commands.
            roi=roi[:1].expand_as(roi)
        t=torch.linspace(0,1,n,device='cuda')
        duration=(opt.span/(n-1)) if opt.span else opt.duration
        ramp=((t-opt.start)/duration).clamp(0,1)
        if opt.stop:ramp[t>=opt.stop]=0
        support=F.max_pool2d(roi[:,None],(3,3),1,1)[:,0]
        self.field=(support*guard).reshape(n,300)
        self.ramp=ramp
        self.track=torch.zeros((n,24,5),device='cuda')
    def inlet(self,x):
        w=torch.zeros((x.shape[2],300),device='cuda')
        w[self.ix]=self.field[self.k]
        if opt.mode!='drift':w[self.ix]*=self.ramp[self.k,None]
        self.weight=w
        self.track[self.k,self.step,3]=w[self.ix].sum(-1)
        self.track[self.k,self.step,4]=self.t
        self.rot=None
    def steer(self,layer):
        heads=self.sel[layer]
        def before(mod,inp):
            if not self.active:return
            a=inp[0].reshape(-1,15,20,16,72)
            h=a[:,:,:,heads]
            if opt.mode=='smooth':
                delta=(torch.roll(h,1,opt.axis)-torch.roll(h,-1,opt.axis))*(.5*opt.sign)
            else:
                delta=torch.roll(h,opt.sign,opt.axis)-h
            e=torch.zeros_like(a)
            e[:,:,:,heads]=(delta*(self.weight.reshape(-1,15,20,1,1)*opt.scale)).to(a.dtype)
            self.track[self.k,self.step,0]+=e[self.ix].float().square().sum((1,2,3,4))
            if opt.random:e=e.reshape(-1,300,1152)[...,self.perm]
            return (inp[0]+e.reshape_as(inp[0]),)
        return before
    def correct(self,layer):
        heads=self.sel[layer]
        def hook(mod,args,kw,out):
            if not self.active:return
            past=kw.get('past_kv')
            T=self.weight.shape[0]
            P=0 if past is None else past[0].shape[2]//300
            if self.rot is None:
                start=self.k[0]-self.ix[0]
                assert start>=P
                freq=self.net.feat_rope.base_freqs_w if opt.axis==2 else self.net.feat_rope.base_freqs_h
                offsets=self.ramp[start-P:start+T,None].clone()
                # Rolling KV keeps frame 0 and the most recent P-1 frames.
                if P and start>P:offsets[0]=0
                angle=-opt.sign*opt.scale*offsets*freq
                angle=angle.repeat_interleave(2,-1).reshape(1,1,-1,1,24)
                self.rot=angle.cos(),angle.sin()
            cos,sin=self.rot
            offset=48 if opt.axis==2 else 24
            def twist(z,sl):
                a=z.clone()
                e=z[:,:,:,offset:offset+24].reshape(1,16,-1,300,24)
                rot=e*cos[:,:,sl]+rotate_half(e)*sin[:,:,sl]
                if len(heads)==16:a[...,offset:offset+24]=rot.reshape(1,16,-1,24)
                else:a[:,heads,:,offset:offset+24]=rot[:,heads].reshape(1,len(heads),-1,24).to(z.dtype)
                return a
            new=dict(kw)
            new['rope']=lambda x:twist(kw['rope'](x),slice(P,None))
            if P:new['past_kv']=(twist(past[0],slice(None,P)),past[1])
            alt=mod.forward(*args,**new)
            d=((alt-out).float()*self.weight.reshape(1,-1,1)*opt.gain).reshape(-1,300,1152)
            self.track[self.k,self.step,0]+=d[self.ix].square().sum((1,2))
            if opt.random:d=d[...,self.perm]
            return out+d.to(out.dtype).reshape_as(out)
        return hook
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        self.track[...,0].sqrt_()
        save(r,opt.tag,y,rgb,track=self.track[1:,self.first-1:self.last].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print("DRIFT",opt.tag,key(r),time.monotonic()-self.start)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--at',nargs='+',required=True)
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--axis',type=int,choices=(1,2),default=2)
    a.add_argument('--scale',type=float,required=True)
    a.add_argument('--gain',type=float,default=1.)
    a.add_argument('--mode',choices=['drift','smooth','shift'],required=True)
    a.add_argument('--anchor',action='store_true')
    a.add_argument('--random',action='store_true')
    a.add_argument('--start',type=float,default=.25);a.add_argument('--duration',type=float,default=.4)
    a.add_argument('--span',type=float,help='Fixed number of latent steps over which to apply the motion ramp')
    a.add_argument('--stop',type=float)
    opt=a.parse_args()
    replay(Drift,opt.tag,opt.split,opt.ids)
