"""Rank individual heads by the derivative of a virtual translation of the
current denoising estimate. This is a screen, not evidence of completed motion.
Perturbation magnitudes are zero in these replays. Only pre-generated B masks
are read. Use independent development, then evaluate the frozen edits elsewhere.
"""
from probe_b_causal_space import *
from miniworld.miniworld import rotate_half
class Influence(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=1;self.last=24
        self.inspect=False
        net.requires_grad_(False)
        for j,block in enumerate(net.blocks):
            block.attn.register_forward_pre_hook(self.query(j),with_kwargs=True)
            block.attn.proj.register_forward_pre_hook(self.project(j))
    def reset(self,n):
        self.row=r=sys._getframe(1).f_locals['r']
        self.calls=[0]*n
        self.impulse=torch.zeros(28,3,n,24,16,device='cuda')
        self.mass=torch.zeros(n,24,device='cuda')
        roi,guard=region(r)
        self.roi=F.max_pool2d(roi[:,None],3,1,1)[:,0]*guard
    def query(self,j):
        def before(module,inputs,kwargs):
            if not self.inspect:return
            native=kwargs['rope'];count=-1
            def rotated(x):
                nonlocal count
                count+=1
                z=native(x)
                w=self.scale[j,count].permute(1,0).reshape(1,16,-1,1,1)
                part=z[...,48:].detach()
                jac=rotate_half(part)*self.freq
                offset=w*(jac*self.broad).reshape(1,16,-1,300,24)
                return torch.cat([z[...,:48],z[...,48:]+offset.flatten(2,3)],-1)
            kwargs['rope']=rotated
            return inputs,kwargs
        return before
    def project(self,j):
        def before(module,inputs):
            if not self.inspect:return
            z=inputs[0]
            v=z.detach().reshape(-1,15,20,16,72)
            shift=(torch.roll(v,1,2)-torch.roll(v,-1,2))*.5
            w=self.scale[j,2][:,None,None,:,None]*self.mask[...,None,None]
            return (z+(w*shift).reshape_as(z).to(z.dtype),)
        return before
    def inlet(self,x):
        a=sys._getframe(1).f_locals
        if a['sc']['step']%opt.every!=opt.offset:return
        mask=torch.zeros((x.shape[2],15,20),device='cuda')
        mask[self.ix]=self.roi[self.k]
        self.mask=mask;self.broad=mask.reshape(1,1,-1,1)
        self.freq=-self.net.feat_rope.base_freqs_w.float().repeat_interleave(2)
        self.inspect=True
        with torch.enable_grad():
            self.scale=torch.zeros((28,3,x.shape[2],16),device='cuda',requires_grad=True)
            v=self.net._window_forward(x,a['t'],*a['args'],**a['kwargs'])[0]
            y=seq(x)[self.ix].float()+seq(v)[self.ix].float()*self.t[:,None,None]
            with torch.no_grad():
                image=y.detach().reshape(-1,15,20,48)
                desired=(torch.roll(image,1,2)-torch.roll(image,-1,2)).reshape_as(y)*.5
                desired=desired*self.broad[0,0].reshape(-1,300,1)[self.ix]
                normal=desired.square().sum((1,2)).clamp_min(.1)
                self.mass[self.k,self.step]=normal
            g=torch.autograd.grad(y,self.scale,grad_outputs=desired/normal[:,None,None])[0]
            self.impulse[:,:,self.k,self.step]=g[:,:,self.ix]
        self.inspect=False
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        with np.load(K/(key(r)+'.npz')) as f:assert str(f['latent_hash'])==sha(y.half().contiguous().cpu().numpy().tobytes())
        assert torch.isfinite(self.impulse).all()
        a=self.impulse.cpu().numpy();m=self.mass.cpu().numpy()
        np.savez_compressed(OUT/'rank'/(key(r)+'.npz'),grad=a,mass=m)
        avg=a.sum((2,3))/np.maximum((m>.1).sum(),1)
        for i,k in enumerate(('Q','K','attn')):
            z=avg[:,i]
            print('RANK',key(r),k,'top',[(int(j//16+1),int(j%16),round(float(z.ravel()[j]),5))for j in np.argsort(-abs(z.ravel()))[:8]])
        print('peak',torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--every',type=int,default=3);a.add_argument('--offset',type=int,default=0)
    opt=a.parse_args()
    assert set(opt.ids)<=set(r['episode_index'] for r in sets['dev'])
    b.J=OUT/'rank';b.J.mkdir(exist_ok=True)
    b.Tap=Influence
    pick=selected('train',opt.ids,'rank')
    if pick:b.run('train',pick,False)
