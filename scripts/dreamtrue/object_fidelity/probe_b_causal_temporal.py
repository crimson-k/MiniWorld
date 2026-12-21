"""Probe temporal motion mediation by attention heads. Offset Q and K by
the same amount within a frame. This exactly preserves every within-frame
QK dot product up to arithmetic precision. Inject only the resulting change
to temporal attention at visible object queries. No change to any cached KV.
"""
from probe_b_causal_space import *
from miniworld.miniworld import rotate_half
import inspect
def temporal(q,k,v,am,phase,axis,heads):
    sel=slice(None) if len(heads)==16 else heads
    q=q[:,sel];k=k[:,sel];v=v[:,sel]
    begin=48 if axis==2 else 24
    co,si=phase
    def transform(x):
        z=x[...,begin:begin+24].reshape(1,len(heads),-1,300,24)
        a=z*co[:,:,-z.shape[2]:]+rotate_half(z)*si[:,:,-z.shape[2]:]
        y=x.clone();y[...,begin:begin+24]=a.reshape(x.shape[:3]+(24,)).to(x.dtype)
        return y
    return F.scaled_dot_product_attention(transform(q),transform(k),v,attn_mask=am)
class Temporal(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first,self.last=opt.lo,opt.hi
        self.ranking=opt.mode=='probe'
        self.inspect=False
        net.requires_grad_(False)
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        for item in opt.at:
            s=item.split(':');j=int(s[0])-1
            heads=list(range(16)) if len(s)==1 else list(map(int,s[1].split(',')))
            net.blocks[j].attn.proj.register_forward_pre_hook(self.proj(j,heads))
    def reset(self,n):
        self.row=r=sys._getframe(1).f_locals['r'];self.calls=[0]*n
        self.grad=torch.zeros((28,n,24,16),device='cuda')
        self.track=torch.zeros((n,24,5),device='cuda')
        roi,guard=region(r)
        self.field=(F.max_pool2d(roi[:,None],3,1,1)[:,0]*guard).reshape(n,300)
        self.timeline=(torch.arange(n,device='cuda')-opt.start*(n-1)).clamp(0.,opt.duration*(n-1))
        self.timeline*=opt.scale*opt.sign
        self.frame_cut=int(opt.stop*n) if opt.stop else n
    def proj(self,j,heads):
        def pre(mod,inp):
            if not self.inspect:return
            f=inspect.currentframe().f_back
            while f.f_code.co_name!='forward' or 'q' not in f.f_locals:
                f=f.f_back
            context=f.f_locals
            with torch.no_grad():
                q,k,v,am=[context[t] for t in ('q','k','v','attn_mask')]
                if self.phase is None:
                    n=k.shape[2]//300; m=q.shape[2]//300
                    freq=self.net.feat_rope.base_freqs_w if opt.axis==2 else self.net.feat_rope.base_freqs_h
                    end=self.k[0]-self.ix[0]+m
                    shift=self.timeline[end-n:end].clone()
                    if n>m and end>n:shift[0]=0
                    theta=-(shift-shift[-1])[:,None]*freq
                    theta=theta.repeat_interleave(2,-1).reshape(1,1,-1,1,24)
                    self.phase=theta.cos(),theta.sin()
                attn=temporal(q,k,v,am,self.phase,opt.axis,heads)
                z=inp[0].reshape(-1,300,16,72)
                d=(attn.transpose(1,2).reshape(-1,300,len(heads),72).float()-z[:,:,heads].float())*self.weight[...,None,None]
                if len(heads)!=16:
                    full=torch.zeros_like(z,dtype=torch.float32);full[:,:,heads]=d;d=full
                if not self.ranking:
                    self.track[self.k,self.step,0]+=(opt.gain*d[self.ix]).square().sum((1,2,3))
                    if opt.random:d=d.reshape(-1,300,1152)[...,self.perm].reshape_as(z)
            del f,context
            pert=(self.alpha[j][:,None,:,None] if self.ranking else opt.gain)*d
            return (inp[0]+pert.reshape_as(inp[0]).to(inp[0].dtype),)
        return pre
    def inlet(self,x):
        c=sys._getframe(1).f_locals
        self.inspect=False
        if self.ranking and c['sc']['step']%opt.every!=opt.offset:return
        self.weight=torch.zeros((x.shape[2],300),device='cuda')
        self.weight[self.ix]=self.field[self.k]
        self.track[self.k,self.step,3]=self.weight[self.ix].sum(-1)
        self.track[self.k,self.step,4]=self.t
        if not self.ranking:
            for i,k in zip(self.ix,self.k):
                if k>=self.frame_cut:self.weight[i]=0
        self.phase=None
        self.inspect=True
        if not self.ranking:return
        with torch.enable_grad():
            self.alpha=torch.zeros(28,x.shape[2],16,device='cuda',requires_grad=True)
            v=self.net._window_forward(x,c['t'],*c['args'],**c['kwargs'])[0]
            y=seq(x)[self.ix].float()+seq(v)[self.ix].float()*self.t[:,None,None]
            with torch.no_grad():
                z=y.detach().reshape(-1,15,20,48)
                d=(torch.roll(z,1,opt.axis)-torch.roll(z,-1,opt.axis))*.5*opt.sign
                d=d.reshape_as(y)*self.weight[self.ix][...,None]
                power=d.square().sum((1,2)).clamp_min(.1)
                self.track[self.k,self.step,2]=power
            g=torch.autograd.grad(y,self.alpha,grad_outputs=d/power[:,None,None])[0]
            self.grad[:,self.k,self.step]=g[:,self.ix]
        self.inspect=False
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        if self.ranking:
            with np.load(K/(key(r)+'.npz')) as f:assert str(f['latent_hash'])==sha(y.half().contiguous().cpu().numpy().tobytes())
            assert torch.isfinite(self.grad).all()
            a=self.grad.cpu().numpy()
            m=self.track[...,2].cpu().numpy()
            np.savez_compressed(OUT/opt.tag/(key(r)+'.npz'),grad=a,mass=m)
            z=a.sum((1,2))/np.maximum((m>.1).sum(),1)
            print('DRIVER',key(r),[(int(h//16+1),int(h%16),round(float(z.ravel()[h]),6)) for h in np.argsort(-abs(z.ravel()))[:12]])
        else:
            self.track[...,0].sqrt_()
            save(r,opt.tag,y,rgb,track=self.track[1:,self.first-1:self.last].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print("TIME",opt.tag,key(r),time.monotonic()-self.start)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--at',nargs='+',default=list(map(str,range(1,29))))
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--sign',type=int,choices=[-1,1],default=1)
    a.add_argument('--axis',type=int,choices=(1,2),default=2)
    a.add_argument('--scale',type=float,default=.10)
    a.add_argument('--gain',type=float,default=1.)
    a.add_argument('--mode',choices=['probe','edit'],required=True)
    a.add_argument('--random',action='store_true')
    a.add_argument('--start',type=float,default=0.);a.add_argument('--duration',type=float,default=1.)
    a.add_argument('--stop',type=float)
    a.add_argument('--every',type=int,default=4);a.add_argument('--offset',type=int,default=1)
    opt=a.parse_args()
    if opt.mode=='probe':
        assert set(opt.ids)<=set(r['episode_index'] for r in sets['dev'])
        b.J=OUT/opt.tag;b.J.mkdir(exist_ok=True);b.Tap=Temporal
        pick=selected('train',opt.ids,opt.tag)
        if pick:b.run('train',pick,False)
    else:
        replay(Temporal,opt.tag,opt.split,opt.ids)
