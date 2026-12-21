"""Causal intervention at hidden 24 by its decodable visible-outline tangent.
The desired field (signed turn or shift) is a fixed probe instruction, not a GT
state. The auxiliary decoder only reads the same-pass hidden state, denoising t
and FK silhouette from the identical control stream. Its gradient rotates the
hidden coordinates. No generated frames, sampler outputs or velocity are edited.
"""
from probe_b_causal_basis import *
from probe_b_causal_edge import EdgeSupport,basis
import argparse
class Turn(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=opt.lo;self.last=opt.hi
        with torch.inference_mode(False),torch.random.fork_rng(devices=[0]):
            self.model=EdgeSupport()
            bank=torch.load(OUT/'delta24'/(opt.readout+'.pt'),weights_only=True,map_location='cpu')
            keys=set(int(r['episode_index'])for r in sets['fit'])
            assert set(bank['fit']+bank['valid'])<=keys
            self.model.load_state_dict(bank['model'],strict=True)
            self.model.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        if opt.basis=='response':self.U=basis().clone()
        if opt.basis in ('v','both'):
            z=torch.load(OUT/'spatial6.pt',weights_only=True,map_location='cpu')
            assert set(z['keys'])<=set(map(key,sets['fit']))
            w=z['w'][z['layers'].index(24),:,48:96].transpose(-2,-1).float().cuda()
            if opt.basis=='both':w=torch.cat((w,basis().expand(24,-1,-1)),dim=2)
            self.U=torch.linalg.qr(w).Q.contiguous()
        yy,xx=torch.meshgrid(torch.arange(60,device='cuda'),torch.arange(80,device='cuda'),indexing='ij')
        self.xy=torch.stack((xx,yy),-1).float()[None]+.5
        self.size=torch.tensor([80,60],device='cuda')
        net.blocks[23].register_forward_hook(self.hook)
    def reset(self,n):
        self.calls=[0]*n
        r=self.row=sys._getframe(1).f_locals['r']
        assert key(r) not in {key(s) for s in sets['fit']}
        h=torch.tensor((robot(r,range(length(r)))[...,3]>0).astype('f'),device='cuda')
        def group(a):
            m=F.avg_pool2d(h[:,None],a,a)
            return torch.cat([m[:1],m[1:].view(-1,4,*m.shape[1:]).mean(1)])
        self.arm=group(16).view(n,300)
        self.fg=(1.-group(4)*2.5).clamp(0,1)
        self.keep=(1.-self.arm*opt.guard).clamp(0,1)
        t=torch.linspace(0,1,n,device='cuda')
        self.ramp=((t-opt.start)/opt.duration).clamp(0,1)
        if opt.stop:self.ramp[t>=opt.stop]=0
        self.track=torch.zeros((n,24,5),device='cuda')
    def target(self,p):
        m=(p-.18).clamp_min(0)
        mass=m.sum((2,3))
        # Offset in the local coordinates of this object, never the reference.
        origin=(m[:,0,:,:,None]*self.xy).sum((1,2))/mass.clamp_min(1)
        x,y=(self.xy-origin[:,None,None]).unbind(-1)
        def move(side):
            from math import cos,sin
            a=side*opt.angle
            delta=torch.stack(((cos(a)-1)*x-sin(a)*y-side*opt.dx/4,
                          sin(a)*x+(cos(a)-1)*y-side*opt.dy/4),-1)
            return F.grid_sample(p,(self.xy+delta)*2/self.size-1,align_corners=False)
        change=(move(1)-move(-1))*.5*self.fg[self.k]
        return change, (mass/12).clamp(max=1)
    @torch.autocast('cuda',enabled=False)
    def hook(self,m,inp,out):
        if not self.active:return
        h=out.reshape(-1,300,1152)
        x=h[self.ix].float()
        with torch.inference_mode(False),torch.enable_grad():
            z=x.clone().requires_grad_(True)
            w=self.model(z,self.arm[self.k].clone(),self.t.clone()).view(-1,1,60,80)
            with torch.no_grad():
                p=w.sigmoid()
                d,quality=self.target(p)
            g=torch.autograd.grad(w,z,grad_outputs=d)[0].float()
        if opt.basis=='full':offset=g
        else:
            U=self.U[self.step] if self.U.ndim==3 else self.U
            offset=(g@U)@U.transpose(-2,-1)
        mask=F.avg_pool2d(p,4,4)
        local=F.max_pool2d(mask,3,1,1).view(-1,300)*self.keep[self.k]*quality
        offset=offset*(local*3).clamp(max=1)[:,:,None]
        prod=(offset*g).sum((1,2)).clamp_min(1.e-6)
        gain=opt.gain*d.square().sum((1,2,3))/prod
        offset=offset*gain[:,None,None]
        cap=opt.cap*x.norm(dim=-1,keepdim=True)
        offset=offset*(cap/offset.norm(dim=-1,keepdim=True).clamp_min(1.e-5)).clamp(max=1)
        offset=offset*(self.ramp[self.k]*opt.sign)[:,None,None]
        if opt.random:offset=offset[...,self.perm]
        self.track[self.k,self.step,0]=offset.norm(dim=(1,2))
        self.track[self.k,self.step,1]=x.norm(dim=(1,2))
        self.track[self.k,self.step,2]=d.flatten(1).norm(dim=1)
        self.track[self.k,self.step,3]=(offset*g).sum((1,2))
        self.track[self.k,self.step,4]=self.t
        rst=h.clone()
        rst[self.ix]=(x+offset).to(h.dtype)
        return rst.reshape_as(out)
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24} and self.track.isfinite().all()
        if opt.gain==0:
            with np.load(OUT/'base'/(key(r)+'.npz')) as f:
                assert sha(y.half().contiguous().cpu().numpy().tobytes())==str(f['code'])
        v=self.track[1:,self.first-1:self.last].cpu().numpy()
        save(r,opt.tag,y,rgb,track=v,settings=json.dumps(vars(opt),sort_keys=True))
        print('TURN',key(r),v.mean((0,1)),time.monotonic()-self.start)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',nargs='+',type=int)
    a.add_argument('--readout',default='eb24')
    a.add_argument('--basis',default='response',choices=['response','v','full','both'])
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--angle',type=float,default=0.)
    a.add_argument('--dx',type=float,default=0.)
    a.add_argument('--dy',type=float,default=0.)
    a.add_argument('--cap',type=float,default=.05)
    a.add_argument('--gain',type=float,default=4.)
    a.add_argument('--guard',type=float,default=4.)
    a.add_argument('--start',type=float,default=.3);a.add_argument('--duration',type=float,default=.3)
    a.add_argument('--stop',type=float)
    a.add_argument('--random',action='store_true')
    opt=a.parse_args()
    assert abs(opt.angle)+abs(opt.dx)+abs(opt.dy)>0
    replay(Turn,opt.tag,opt.split,opt.ids)

