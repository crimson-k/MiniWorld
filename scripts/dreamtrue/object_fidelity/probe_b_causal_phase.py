"""Spatial phase or attention-output interventions inside DiT, never inside
VACE. Preserve the original rendering, initial latent, noise and solver.
The unedited generated movie supplies only an object support, not any RGB.
"""
from probe_b_causal_space import *
from miniworld.miniworld import rotate_half
class AttentionTrace(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first,self.last=opt.lo,opt.hi
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        self.headmask=torch.zeros(1,1,16,1,device='cuda')
        self.headmask[:,:,opt.heads]=1
        for j in opt.layers:
            attn=net.blocks[j-1].attn
            if opt.phase=='proj':
                attn.proj.register_forward_pre_hook(self.shift_attention)
            else:
                attn.register_forward_pre_hook(self.qkv,with_kwargs=True)
    def reset(self,n):
        self.row=r=sys._getframe(1).f_locals['r']
        self.calls=[0]*n
        roi,guard=region(r)
        start=opt.start;end=start+opt.duration
        t=torch.linspace(0,1,n,device='cuda')
        ramp=((t-start)/opt.duration).clamp(0,1)
        if opt.stop:ramp[t>=opt.stop]=0
        self.axis=1 if opt.axis=='y' else 2
        support=F.max_pool2d(roi[:,None],(3,3),1,1)[:,0]
        self.field=(ramp[:,None,None]*support*guard).reshape(n,300)
        self.amplitude=self.field*opt.scale
        self.track=torch.zeros((n,24,5),device='cuda')
    def inlet(self,x):
        self.track[self.k,self.step,3]=self.amplitude[self.k].sum(-1)
        self.track[self.k,self.step,4]=self.t
        gain=self.amplitude[self.k]
        w=torch.zeros((x.shape[2],300),device='cuda')
        w[self.ix]=gain
        self.strength=w
        if opt.phase=='proj':return
        rope=self.net.feat_rope
        freq=rope.base_freqs_w if self.axis==2 else rope.base_freqs_h
        angle=(-opt.sign*w[...,None]*freq).reshape(1,1,-1,len(freq)).repeat_interleave(2,-1)
        if opt.random:
            sign=torch.where(self.perm[:len(freq)]%2==1,1.,-1.)
            angle*=sign.repeat_interleave(2)
        self.cos=angle.cos();self.sin=angle.sin()
        offset=rope.dim_t+(rope.dim_h if self.axis==2 else 0)
        self.beg=offset;self.end=offset+self.cos.shape[-1]
    def qkv(self,mod,inp,kw):
        if not self.active:return
        native=kw['rope'];i=0
        def twist(x):
            nonlocal i
            i+=1
            z=native(x)
            if opt.phase=='q' and i==2:return z
            if opt.phase=='k' and i==1:return z
            y=z[...,self.beg:self.end]
            rot=y*self.cos+rotate_half(y)*self.sin
            if len(opt.heads)<16:
                rot=y+(rot-y)*self.headmask.transpose(1,2)
            z[...,self.beg:self.end]=rot.to(z.dtype)
            return z
        kw['rope']=twist
        return inp,kw
    def shift_attention(self,mod,inp):
        if not self.active:return
        h=inp[0].reshape(-1,15,20,1152)
        delta=(torch.roll(h,opt.sign,self.axis)-h).reshape(-1,300,16,72)
        if opt.random:delta=delta.reshape(-1,300,1152)[...,self.perm].reshape_as(delta)
        a=delta*(self.strength[...,None,None]*self.headmask).to(delta.dtype)
        return (inp[0]+a.reshape_as(inp[0]),)
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        c=self.track[1:,self.first-1:self.last].cpu().numpy()
        save(r,opt.tag,y,rgb,track=c,settings=json.dumps(vars(opt),sort_keys=True))
        print("PHASE",opt.tag,key(r),time.monotonic()-self.start)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--layers',type=int,nargs='+',required=True)
    a.add_argument('--heads',type=int,nargs='+',default=list(range(16)))
    a.add_argument('--lo',type=int,required=True);a.add_argument('--hi',type=int,required=True)
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--axis',choices=['x','y'],default='x')
    a.add_argument('--scale',type=float,required=True)
    a.add_argument('--phase',choices=['q','k','qk','proj'],required=True)
    a.add_argument('--random',action='store_true')
    a.add_argument('--start',type=float,default=.25);a.add_argument('--duration',type=float,default=.4)
    a.add_argument('--stop',type=float)
    opt=a.parse_args()
    replay(AttentionTrace,opt.tag,opt.split,opt.ids)
