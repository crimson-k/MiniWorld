"""B4000 spatial intervention. The probe is fitted on independent training rollouts.
All edits operate inside a single block; no x_t, video, attention mask, FK, KV,
sampler update or output is overwritten. The visible support comes from a frozen
unedited rollout; no target frames, annotations or scene assets are consumed.
"""
from probe_b_causal_basis import *
import argparse
def region(r):
    file=OUT/'base'/(key(r)+'.npz')
    with np.load(file) as src:
        prob=torch.tensor(src['m'][:,0],device='cuda',dtype=torch.float32)/255.
    arm=torch.from_numpy((robot(r,range(length(r)))[...,3]>0).astype('f')).cuda()
    def pool(q):
        q=F.avg_pool2d(q[:,None],16,16)[:,0]
        return torch.cat([q[:1],q[1:].reshape(-1,4,15,20).mean(1)])
    vis=pool(((prob-.35)/.50).clamp(0,1))
    roi=(vis*3.5).clamp(max=1)
    halo=F.max_pool2d(roi[:,None],3,1,1)[:,0]
    protect=(1.-pool(arm)*2.5).clamp(0,1)
    return (roi+.28*(halo-roi))*protect,protect
class Edit(Active):
    @torch.autocast('cuda',enabled=False)
    def __init__(self,net):
        super().__init__(net)
        p=torch.load(OUT/(opt.projection+'.pt'),map_location='cpu',weights_only=True)
        self.first=opt.lo;self.last=opt.hi
        assert 1<=self.first<=self.last<=24
        w=p['w'][p['layers'].index(opt.layer)].cuda()
        self.A=w[:,:48];self.U=w[:,48:96];self.B=w[:,96:97]
        self.inv=torch.linalg.pinv(self.U)
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(opt.shuffle)).cuda()
        net.blocks[opt.layer-1].register_forward_hook(self.hook)
    def reset(self,n):
        r=sys._getframe(1).f_locals['r']
        self.row=r
        self.calls=[0]*n
        roi,guard=region(r)
        time=torch.linspace(0,1,n,device='cuda')
        ramp=((time-opt.start)/opt.duration).clamp(0,1)
        envelope=torch.sin(ramp*torch.pi/2)**2
        dir=opt.sign
        if dir==0:dir=1
        self.side=dir
        if opt.axis=='y':
            self.axis=1
        else:self.axis=2
        def roll(a):
            return torch.roll(a,self.side,self.axis)
        rolled=roll(roi)
        mask=torch.maximum(roi,rolled)*guard*roll(guard)
        if self.axis==2:mask[:,:,(0,-1)]=0
        if self.axis==1:mask[:,(0,-1)]=0
        self.mask=mask.reshape(n,300,1)
        self.gain=self.mask*envelope[:,None,None]
        self.track=torch.zeros((n,24,5),device='cuda')
    def inlet(self,x):
        self.a=seq(x)[self.ix].float()
    @torch.autocast('cuda',enabled=False)
    def hook(self,mod,inp,out):
        if not self.active:return
        z=out.reshape(-1,300,1152)
        h=z[self.ix].float()
        s=self.step
        a=self.a
        resid=h-(a@self.A[s]+self.B[s])
        w=self.U[s]
        v=resid@self.inv[s]
        t=self.t[:,None,None].clamp_min(.05)
        intent=a+t*v
        def translate(m):
            return torch.roll(m.reshape(len(m),15,20,-1),self.side,self.axis).reshape_as(m)-m
        if opt.mode=='project':
            diff=translate(intent)@w/t
        elif opt.mode=='raw':
            diff=translate(h)
        elif opt.mode=='resid':
            diff=translate(resid+(a/t)@w)
        elif opt.mode=='tangent':
            def flank(n):
                return torch.roll(intent.reshape(len(h),15,20,-1),n,self.axis).reshape_as(intent)
            diff=((flank(self.side)-flank(-self.side))*.5)@w/t
        strength=self.gain[self.k]*opt.scale
        delta=diff*strength
        if opt.random:delta=delta[...,self.perm]
        new=(h+delta).to(out.dtype)
        self.track[self.k,s,0]=((new.float()-h)**2).sum((1,2)).sqrt()
        self.track[self.k,s,1]=(h**2).sum((1,2)).sqrt()
        self.track[self.k,s,2]=v.square().mean((1,2)).sqrt()
        self.track[self.k,s,3]=strength.sum((1,2))
        self.track[self.k,s,4]=self.t
        edited=z.clone()
        edited[self.ix]=new
        return edited.reshape_as(out)
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        c=self.track[1:,self.first-1:self.last].cpu().numpy()
        assert np.isfinite(c).all()
        print("CHANGE",opt.tag,key(r),c.mean((0,1)),time.monotonic()-self.start)
        save(r,opt.tag,y,rgb,track=c,settings=json.dumps(vars(opt),sort_keys=True))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--layer',type=int,required=True)
    a.add_argument('--lo',type=int,required=True);a.add_argument('--hi',type=int,required=True)
    a.add_argument('--sign',type=int,choices=[-1,1],required=True)
    a.add_argument('--axis',choices=['x','y'],default='x')
    a.add_argument('--scale',type=float,required=True)
    a.add_argument('--mode',choices=['project','resid','raw','tangent'],default='project')
    a.add_argument('--random',action='store_true')
    a.add_argument('--shuffle',type=int,default=31139)
    a.add_argument('--start',type=float,default=.25);a.add_argument('--duration',type=float,default=.4)
    a.add_argument('--projection',default='spatial6')
    opt=a.parse_args()
    replay(Edit,opt.tag,opt.split,opt.ids)
