"""Take one local direction in the frozen model's hidden stream.
The objective is the directional derivative of the current denoising estimate
at the object, computed at fixed x and fixed command. Only h is edited, and
the sampler receives the velocity from an ordinary forward after the edit.
"""
import probe_b_causal_space as spatial
from probe_b_causal_space import *
class LocalDerivative(Edit):
    def __init__(self,net):
        net.requires_grad_(False)
        self.tracing=False
        super().__init__(net)
    def hook(self,mod,inp,out):
        if not self.active:return
        if self.tracing:
            self.anchor=out.detach().requires_grad_(True)
            return self.anchor
        z=out.reshape(-1,300,1152)
        h=z[self.ix].float()
        new=(h+self.edit).to(z.dtype)
        self.track[self.k,self.step,0]=((new.float()-h)**2).sum((1,2)).sqrt()
        self.track[self.k,self.step,1]=h.norm(dim=(1,2))
        self.track[self.k,self.step,2]=self.edit.norm(dim=(1,2))
        self.track[self.k,self.step,3]=self.gain[self.k].sum((1,2))
        self.track[self.k,self.step,4]=self.t
        new_z=z.clone();new_z[self.ix]=new
        return new_z.reshape_as(out)
    def inlet(self,x):
        a=sys._getframe(1).f_locals
        self.tracing=True
        with torch.enable_grad():
            v=self.net._window_forward(x,a['t'],*a['args'],**a['kwargs'])[0]
            u=seq(v)[self.ix].float()
            with torch.no_grad(),torch.autocast('cuda',enabled=False):
                t=self.t[:,None,None].clamp_min(.05)
                y=seq(x)[self.ix].float()+t*u
                img=y.reshape(-1,15,20,48)
                dest=torch.roll(img,self.side,self.axis).reshape_as(y)
                dv=(dest-y)*self.gain[self.k]/t
                if opt.velocity_only:dv*=t
            g=torch.autograd.grad(u,self.anchor,grad_outputs=dv)[0].reshape(-1,300,1152)[self.ix].float()
        self.tracing=False
        with torch.autocast('cuda',enabled=False):
            # Impose locality on both the target and the intervention.
            h=self.anchor.detach().reshape(-1,300,1152)[self.ix].float()
            grad=g*self.mask[self.k]
            if opt.subspace:
                P=self.U[self.step];inv=self.inv[self.step]
                grad=(grad@inv)@P
            inner=(grad*g).sum((1,2),keepdim=True).clamp_min(1.e-6)
            change=opt.scale*dv.square().sum((1,2),keepdim=True)/inner
            d=grad*change
            radius=opt.cap*h.norm(dim=-1,keepdim=True)
            d=d*(radius/d.norm(dim=-1,keepdim=True).clamp_min(1.e-5)).clamp_max(1)
            if opt.random:d=d[...,self.perm]
            self.edit=d
            del self.anchor
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--layer',type=int,required=True)
    a.add_argument('--lo',type=int,required=True);a.add_argument('--hi',type=int,required=True)
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--axis',choices=['x','y'],default='x')
    a.add_argument('--scale',type=float,required=True)
    a.add_argument('--cap',type=float,default=.4)
    a.add_argument('--subspace',action='store_true');a.add_argument('--velocity-only',action='store_true')
    a.add_argument('--random',action='store_true')
    a.add_argument('--shuffle',type=int,default=31139)
    a.add_argument('--start',type=float,default=.25);a.add_argument('--duration',type=float,default=.4)
    a.add_argument('--projection',default='spatial6')
    opt=a.parse_args()
    spatial.opt=opt
    replay(LocalDerivative,opt.tag,opt.split,opt.ids)
