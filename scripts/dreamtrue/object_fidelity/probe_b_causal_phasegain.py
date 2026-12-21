"""Relocate *past keys* of three temporal heads without changing queries, current
keys, any values, the previously emitted video, instructions, or the image decoder.
Use only the predicted support in frame 0 and the FK command silhouette.
Apply the change gradually to key phase rather than blending the values.
A random control shuffles the channel order of the matched attention residual.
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
        self.support=(support*guard).reshape(n,300)
        t=torch.linspace(0,1,n,device='cuda')
        duration=(opt.span/(n-1)) if opt.span else opt.duration
        ramp=((t-opt.start)/duration).clamp(0,1)
        if opt.stop:ramp[t>=opt.stop]=0
        freq=self.net.feat_rope
        self.ramp=ramp
        self.dx=freq.base_freqs_w.float().repeat_interleave(2)[None,None,None]
        self.dy=freq.base_freqs_h.float().repeat_interleave(2)[None,None,None]
        self.track=torch.zeros((n,24,5),device='cuda')
        print('PIVOT',key(r),salient.sum().item())
    def inlet(self,x):
        w=torch.zeros((x.shape[2],300),device='cuda')
        w[self.ix]=self.field[self.k]
        gain=self.ramp[self.k]
        self.phase_gain=gain.mean()[None,None,None,None]
        w[self.ix]*=(gain>0).float()[:,None]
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
            if not P:return
            if self.rot is None:
                start=self.k[0]-self.ix[0]
                assert start>=P
                pts=self.support[start-P:start].clone()
                if start>P:pts=torch.cat([self.support[:1],pts[1:]])
                if opt.exclude_first:pts[0:1]=0.
                if opt.first_only:pts[1:]=0.
                phase=pts.reshape(1,1,-1,1)*opt.sign*opt.scale*(self.dx if opt.axis==2 else self.dy)
                phase=phase*self.phase_gain
                self.rot=phase.cos(),phase.sin()
            cos,sin=self.rot
            offset=slice(48,72)if opt.axis==2 else slice(24,48)
            # Keys and values cached by the original sampler remain read-only.
            # Rotate horizontal or vertical phases of past object keys alone.
            k=past[0].clone()
            z=k[:,heads,:,offset].float()
            k[:,heads,:,offset]=(z*cos+rotate_half(z)*sin).to(k.dtype)
            new=dict(kw,past_kv=(k,past[1]))
            alt=mod.forward(*args,**new)
            d=((alt-out).float()*self.weight.reshape(1,-1,1)*opt.gain).reshape(-1,300,1152)
            self.track[self.k,self.step,0]+=d[self.ix].square().sum((1,2))
            if opt.random:d=d[...,self.perm]
            return out+d.to(out.dtype).reshape_as(out)
        return hook
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        self.track[...,0].sqrt_()
        if opt.scale==0 or opt.gain==0:
            with np.load(OUT/'base'/(key(r)+'.npz'))as a:assert str(a['code'])==sha(y.half().contiguous().cpu().numpy().tobytes())
            print("EXACT ZERO CONTROL",key(r))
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
    a.add_argument("--exclude-first",action="store_true")
    a.add_argument("--first-only",action="store_true")
    opt=a.parse_args()
    opt.smooth_phase=True
    assert opt.mode=="drift" and not opt.rotation and not (opt.first_only and opt.exclude_first)
    replay(Drift,opt.tag,opt.split,opt.ids)
