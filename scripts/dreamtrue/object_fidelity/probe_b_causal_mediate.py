"""Isolate causal mediation by command-sensitive hidden coordinates.
The probe computes a counterfactual at the identical x_t, same noise/clean KV,
timestep and history. The actual run uses the unmodified command render; a
spatially gated hidden-state difference is the only intervention. The donor
uses a paired control stream (development only) or a translated virtual gripper.
No pose label or future image is used at any point.
"""
from probe_b_causal_exchange import window
import probe_b_causal_exchange as exchange
from probe_b_causal_space import *
from miniworld.dreamtrue import encode_render
class Done(Exception):pass
class Mediate(Active):
    def __init__(self,net):
        super().__init__(net);self.first=opt.lo;self.last=opt.hi
        self.virtual=False
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        if opt.rank:
            weights=torch.load(OUT/(opt.basis+'.pt'),map_location='cpu',weights_only=True)
            assert set(weights['keys'])<=set(map(key,sets['fit']))
            self.U=weights['weights'][opt.layer,opt.remove_arm][:,:opt.rank].cuda().float().contiguous()
            if opt.scramble:
                self.U=self.U[self.perm]
        net.blocks[opt.layer-1].register_forward_hook(self.hook)
        self.committing=False
        if opt.kv!='off':
            original=net._window_forward
            def write(x,t,*args,**kwargs):
                if self.virtual or not kwargs.get('return_kv',False):
                    return original(x,t,*args,**kwargs)
                start=kwargs['render_start']
                self.ix=[i for i in range(x.shape[2]) if self.begin<=start+i<self.finish]
                if not self.ix:return original(x,t,*args,**kwargs)
                self.active=True;self.committing=True
                self.k=[start+i for i in self.ix]
                self.step=[24]*len(self.k)
                self.t=t[0,self.ix].float()
                try:
                    self.inlet(x)
                    return original(x,t,*args,**kwargs)
                finally:
                    self.committing=False;self.active=False
            net._window_forward=write
    def reset(self,n):
        cap=sys._getframe(1)
        self.row=r=cap.f_locals['r'];self.calls=[0]*n
        obs=cap.f_back.f_locals
        vae=obs['vae']
        ctx=self.net.vace.context
        render=obs['batch']['render']
        assert render.ndim==5 and render.shape[0]==1
        m=render.size(1)
        if opt.virtual in ('feature','self'):
            assert abs(opt.dx)<=16
            L=ctx.shape[1]
            assert L>=n and ctx.shape[2]==300
            t=torch.arange(L,device='cuda',dtype=torch.float32)*4
            prog=((t-m*opt.start)/max(1,opt.ease)).clamp(0,1)
            self.progress=prog[:n]
            ctx5=ctx.reshape(1,L,15,20,-1)
            df=torch.roll(ctx5,opt.sign,1+opt.axis)-ctx5
            df.select(1+opt.axis,0 if opt.sign>0 else -1).zero_()
            altered=ctx5+df*(opt.dx/16.*prog).to(df.dtype)[None,:,None,None,None]
            self.alt=altered.reshape_as(ctx)
            if opt.odd_motion:
                assert opt.virtual=='feature' and opt.kv=='off'
                opposite=torch.roll(ctx5,-opt.sign,1+opt.axis)-ctx5
                opposite.select(1+opt.axis,-1 if opt.sign>0 else 0).zero_()
                self.opposite=(ctx5+opposite*(opt.dx/16.*prog).to(df.dtype)[None,:,None,None,None]).reshape_as(ctx)
        elif opt.virtual=='pair':
            other=exchange.alt(r)
            raw=torch.tensor(other[np.arange(m).clip(max=len(other)-1)],device='cuda')[None]
        else:
            # Virtual hand only in the masked feature intervention, not in the
            # actual renderer, the unedited blocks or the KV-history producer.
            raw=render.cuda().contiguous();temp=torch.zeros_like(raw)
            begin=round(m*opt.start);offset=opt.sign*opt.dx
            temp[:,:begin]=raw[:,:begin]
            for i in range(begin,m):
                dist=int(round(offset*min(1.,(i-begin+1)/opt.ease))) if opt.ease else offset
                if dist>0:temp[:,i,:,dist:]=raw[:,i,:,:-dist]
                elif dist<0:temp[:,i,:,:dist]=raw[:,i,:,-dist:]
                else:temp[:,i]=raw[:,i]
            raw=temp
        if opt.virtual not in ('feature','self'):
            with torch.random.fork_rng(devices=[0]):
                rgbd,occ=encode_render(vae,raw)
                self.net.vace.condition(rgbd,occ)
            self.alt=self.net.vace.context
            self.net.vace.context=ctx
        assert ctx.shape==self.alt.shape
        base,hand=window(r,'base')
        if opt.virtual=='pair':
            d,q=window(r,'donor')
            base=torch.maximum(base,d)
        elif opt.virtual in ('feature','self'):
            q=hand+(torch.roll(hand,opt.sign,opt.axis)-hand)*(opt.dx/16.*prog[:n])[:,None,None]
        else:
            q=F.avg_pool2d(occ[0,:,:length(r)].transpose(0,1).float(),16,16)[:,0]
            q=torch.cat([q[:1],q[1:].reshape(-1,4,15,20).mean(1)])
        if opt.odd_motion or opt.symmetric:
            assert opt.virtual=='feature'
            other=hand+(torch.roll(hand,-opt.sign,opt.axis)-hand)*(opt.dx/16.*prog[:n])[:,None,None]
            q=torch.maximum(q,other)
        field=F.max_pool2d(base[:,None],3,1,1)[:,0]
        keep=(1.-torch.maximum(hand,q*opt.guard_other)*opt.guard).clamp_min(0)
        self.mask=(field*keep).view(n,300,1)
        self.track=torch.zeros((n,25,5),device='cuda')
        self.finish=n*opt.stop
        self.begin=n*opt.start
    def inlet(self,x):
        if opt.kv=='only' and not self.committing:
            self.run=False
            return
        self.run=any(self.begin<=k<self.finish for k in self.k)
        if not self.run or opt.virtual=='self':return
        a=sys._getframe(1).f_locals
        current=self.net.vace.context
        self.virtual=True
        try:
            for i,context in enumerate((self.alt,self.opposite) if opt.odd_motion else (self.alt,)):
                self.net.vace.context=context
                try:
                    self.net._window_forward(x,a['t'],*a['args'],**a['kwargs'])
                    raise RuntimeError('Missing capture')
                except Done:pass
                if opt.odd_motion:
                    if i==0:self.direct=self.h
                    else:self.h=(self.direct.float()-self.h.float())*.5
        finally:
            self.net.vace.context=current
            self.virtual=False
    def hook(self,mod,inp,out):
        if not self.active or not self.run:return
        states=out[0] if self.committing else out
        z=states.reshape(-1,300,1152)
        if self.virtual:
            self.h=z[self.ix]
            raise Done()
        w=self.mask[self.k]*opt.gain
        for i,k in enumerate(self.k):
            if k<self.begin or k>=self.finish:w[i]=0
        x=z[self.ix].float()
        if opt.virtual=='self':
            # No VACE or command variant here. Intervene only on the current
            # hidden state in the fitted motion subspace at the chosen block.
            y=x.reshape(-1,15,20,1152)
            dh=torch.roll(y,opt.sign,2)-y
            dh[:,:,0 if opt.sign>0 else -1]=0
            delta=w*dh.reshape_as(x)*(opt.dx/16.*self.progress[self.k,None,None])
        else:
            delta=w*(self.h if opt.odd_motion else self.h.float()-x)
        if opt.rank:
            with torch.autocast('cuda',enabled=False):
                sub=delta@self.U@self.U.T
                if opt.residual:sub=delta-sub
                if opt.match:
                    norm=delta.norm(dim=-1,keepdim=True)
                    sub=sub*(norm/sub.norm(dim=-1,keepdim=True).clamp_min(1e-7))
                delta=sub
        if opt.random:delta=delta[...,self.perm]
        self.track[self.k,self.step,0]=delta.norm(dim=(1,2))
        self.track[self.k,self.step,1]=x.norm(dim=(1,2))
        self.track[self.k,self.step,3]=w.sum((1,2))
        self.track[self.k,self.step,4]=self.t
        y=z.clone();y[self.ix]=(x+delta).to(z.dtype)
        changed=y.reshape_as(states)
        return (changed,out[1]) if self.committing else changed
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        if opt.kv!='off':
            assert torch.count_nonzero(self.track[:,24,0])>0
            if opt.kv=='only':assert torch.count_nonzero(self.track[:,:24,0])==0
        save(r,opt.tag,y,rgb,track=self.track[1:,self.first-1:self.last].cpu().numpy(),kv_track=self.track[:,24].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print('MEDIATE',key(r),time.monotonic()-self.start)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',nargs='+',type=int)
    a.add_argument('--layer',type=int,required=True)
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--gain',type=float,default=1.)
    a.add_argument('--start',type=float,default=.22);a.add_argument('--stop',type=float,default=1.)
    a.add_argument('--guard',type=float,default=3.);a.add_argument('--guard-other',type=float,default=1.)
    a.add_argument('--virtual',choices=['pair','offset','feature','self'],default='pair')
    a.add_argument('--ease',type=int,default=0)
    a.add_argument('--dx',type=int,default=16);a.add_argument('--sign',type=int,choices=[-1,1],default=1)
    a.add_argument('--random',action='store_true')
    a.add_argument('--basis',default='mediator12')
    a.add_argument('--rank',type=int,default=0,choices=[0,4,8,16,32,64,128,256])
    a.add_argument('--remove-arm',type=int,choices=[0,16,64],default=0)
    a.add_argument('--residual',action='store_true')
    a.add_argument('--match',action='store_true')
    a.add_argument('--odd-motion',action='store_true')
    a.add_argument('--axis',type=int,choices=(1,2),default=2)
    a.add_argument('--symmetric',action='store_true')
    a.add_argument('--scramble',action='store_true')
    a.add_argument('--kv',choices=['off','only','both'],default='off')
    opt=a.parse_args()
    if opt.axis==1:assert opt.virtual=='feature'
    if opt.virtual=='pair':
        assert opt.split=='train' and set(opt.ids)<=set(r['episode_index']for r in sets['dev'])
        exchange.catalog=rows(opt.split)
    replay(Mediate,opt.tag,opt.split,opt.ids)
