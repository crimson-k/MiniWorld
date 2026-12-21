"""Single-pass DiT intervention about the object center measured only in frame 0. Compare selected heads with a change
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
        # Frozen locator fitted on fit only; inference reads frame 0 and the
        # control stream, not object pose, replay support, or a future image.
        with torch.random.fork_rng(devices=[0]):
            if not hasattr(self,'loc'):self.loc=reader()
            rgb=batchval(read_video(D/r['video'],[0]))
            arm=robot(r,range(length(r)))
            arm0=batchval(arm[:1])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                anchor=self.loc(rgb,rgb,arm0,rgb)[1][2][0,0].float().sigmoid()
        robot_occ=F.avg_pool2d(torch.tensor((arm[...,3]>0).astype('f'),device='cuda')[:,None],16,16)[:,0]
        hand=torch.cat([robot_occ[:1],robot_occ[1:].reshape(-1,4,15,20).mean(1)])
        guard=(1-2.5*hand).clamp(0,1)
        salient=((anchor-.35)/.50).clamp(0,1)
        mask=(F.avg_pool2d(salient[None,None],16,16)*3.5).clamp(max=1)
        support=F.max_pool2d(mask,3,1,1)[0]
        expanded=F.max_pool2d(mask,5,1,2)[0]
        self.field=((.72*support+.28*expanded)*guard).reshape(n,300)
        xy=torch.stack(torch.meshgrid(torch.arange(240,device='cuda'),torch.arange(320,device='cuda'),indexing='ij')[::-1],-1)
        pivot=((xy+.5)*salient[:,:,None]).sum((0,1))/salient.sum().clamp_min(1)/16.
        y,x=torch.meshgrid(torch.arange(15,device='cuda'),torch.arange(20,device='cuda'),indexing='ij')
        x,y=x.flatten()+.5-pivot[0],y.flatten()+.5-pivot[1]
        t=torch.linspace(0,1,n,device='cuda')
        duration=(opt.span/(n-1)) if opt.span else opt.duration
        ramp=((t-opt.start)/duration).clamp(0,1)
        if opt.stop:ramp[t>=opt.stop]=0
        theta=(ramp*opt.sign*opt.scale)[:,None]
        if opt.rotation:
            # Rotate the local coordinate axes about the estimated initial
            # center. Positive means the lower end of a vertical rod moves right.
            dx=(theta.cos()-1)*x-theta.sin()*y
            dy=theta.sin()*x+(theta.cos()-1)*y
        else:
            dx=-theta.expand(n,300)
            dy=torch.zeros_like(dx)
        freq=self.net.feat_rope
        ph=torch.cat([dy[:,:,None]*freq.base_freqs_h,dx[:,:,None]*freq.base_freqs_w],dim=-1)
        ph=ph.repeat_interleave(2,-1)
        self.cs=ph.cos(),ph.sin()
        self.ramp=ramp
        self.track=torch.zeros((n,24,5),device='cuda')
        print('PIVOT',key(r),(16*pivot).cpu().tolist(),salient.sum().item())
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
                cs=[]
                for part in self.cs:
                    win=part[start-P:start+T]
                    if P and start>P:win=torch.cat([part[:1],win[1:]])
                    cs.append(win[None,None])
                self.rot=tuple(cs)
            cos,sin=self.rot
            def twist(z,sl):
                a=z.clone()
                e=z[:,:,:,24:].reshape(1,16,-1,300,48)[:,heads]
                rot=e*cos[:,:,sl]+rotate_half(e)*sin[:,:,sl]
                a[:,heads,:,24:]=rot.reshape(1,len(heads),-1,48).to(z.dtype)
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
    a.add_argument('--rotation',action='store_true')
    a.add_argument('--random',action='store_true')
    a.add_argument('--start',type=float,default=.25);a.add_argument('--duration',type=float,default=.4)
    a.add_argument('--span',type=float,help='Fixed number of latent steps over which to apply the motion ramp')
    a.add_argument('--stop',type=float)
    opt=a.parse_args()
    replay(Drift,opt.tag,opt.split,opt.ids)
