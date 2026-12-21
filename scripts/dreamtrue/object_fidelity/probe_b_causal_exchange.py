"""Paired command mediation. A different command sequence is used only for the
donor; both videos use the recipient's seed, first frame and length. Never read
the donor's video, state, or object labels. Cache native hidden states at matching
block / latent / local denoising round. The recipient keeps its own FK condition.
"""
from probe_b_causal_basis import *
from miniworld.data.robotwin import RoboTwinDataset
from rgb_io import FK
import argparse
layers=(8,16,24)
def other(r):
    q=next(i for i in catalog if i['pair']==r['pair'] and i['episode_index']!=r['episode_index'])
    assert q['split']==r['split']
    return q
def alt(r):
    q=other(r)
    return robot(q,np.arange(length(r)).clip(max=q['raw_length']-1))
def window(row,tag):
    with np.load(OUT/tag/(key(row)+'.npz')) as s:
        m=torch.tensor(s['m'][:,1].astype('f')/255.).cuda()
    def pool(x):
        u=F.avg_pool2d(x[:,None],16,16)[:,0]
        return torch.cat([u[:1],u[1:].reshape(-1,4,15,20).mean(1)])
    visible=(pool(((m-.35)/.45).clamp(0,1))*4).clamp_max(1)
    robot_render=alt(row) if tag=='donor' else robot(row,range(length(row)))
    arm=pool(torch.tensor(robot_render[...,3].astype('f')>0,device='cuda',dtype=torch.float32))
    return visible,arm
class Exchange(Active):
    def __init__(self,net):
        super().__init__(net)
        self.first=opt.lo;self.last=opt.hi
        self.is_donor=opt.tag=='donor'
        self.perm=torch.randperm(1152,generator=torch.Generator().manual_seed(31139)).cuda()
        for l in (layers if self.is_donor else (opt.layer,)):
            net.blocks[l-1].register_forward_hook(self.hook(l))
    def reset(self,n):
        self.row=r=sys._getframe(1).f_locals['r']
        self.calls=[0]*n
        self.paths={l:TMP/'donor'/(key(r)+f'.layer{l}.pt') for l in layers}
        self.h={}
        if self.is_donor:
            for l in layers:self.h[l]=torch.empty((n,24,300,1152),dtype=torch.bfloat16,device='cuda')
        else:
            base,m=window(r,'base');donor,q=window(r,'donor')
            union=torch.maximum(base,donor)
            mask=F.max_pool2d(union[:,None],3,1,1)[:,0]
            keep=(1-torch.maximum(m,q)*opt.protect).clamp_min(0)
            self.mask=(mask*keep).reshape(n,300,1)
            self.h[opt.layer]=torch.load(self.paths[opt.layer],map_location='cuda:0',mmap=True,weights_only=True)
            self.track=torch.zeros((n,24,5),device='cuda')
    def hook(self,l):
        def edit(module,inputs,out):
            if not self.active:return
            z=out.reshape(-1,300,1152)
            h=z[self.ix]
            if self.is_donor:
                assert h.dtype==torch.bfloat16
                self.h[l][self.k,self.step]=h
                return
            b=self.h[l][self.k,self.step].float()
            w=self.mask[self.k]*opt.scale
            d=(b-h.float())*w
            if opt.random:d=d[...,self.perm]
            new=(h.float()+d).to(h.dtype)
            self.track[self.k,self.step,0]=(new.float()-h.float()).norm(dim=(1,2))
            self.track[self.k,self.step,1]=h.float().norm(dim=(1,2))
            self.track[self.k,self.step,2]=d.norm(dim=(1,2))
            self.track[self.k,self.step,3]=w.sum((1,2))
            self.track[self.k,self.step,4]=self.t
            v=z.clone();v[self.ix]=new
            return v.reshape_as(out)
        return edit
    def seal(self,r,y,rgb):
        assert set(self.calls[1:])=={24}
        if self.is_donor:
            for l,path in self.paths.items():
                path.parent.mkdir(parents=True,exist_ok=True)
                self.h[l][0]=0
                torch.save(self.h[l].cpu(),path)
                del self.h[l]
            save(r,opt.tag,y,rgb,other=key(other(r)))
        else:
            save(r,opt.tag,y,rgb,track=self.track[1:,self.first-1:self.last].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print('XFER',opt.tag,key(r),key(other(r)),time.monotonic()-self.start,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag');a.add_argument('split',choices=['train','test'])
    a.add_argument('ids',type=int,nargs='+')
    a.add_argument('--layer',type=int,choices=layers)
    a.add_argument('--lo',type=int,default=1);a.add_argument('--hi',type=int,default=24)
    a.add_argument('--scale',type=float,default=1.)
    a.add_argument('--protect',type=float,default=3.)
    a.add_argument('--random',action='store_true')
    opt=a.parse_args()
    catalog=rows(opt.split)
    if opt.tag=='donor':
        assert opt.lo==1 and opt.hi==24
        old=RoboTwinDataset.__getitem__
        def load(ds,i):
            batch=old(ds,i)
            r=ds.episodes[i]
            ar=alt(r)
            m=len(batch['render'])
            assert m>=len(ar) and m<=r['raw_length']
            batch['render']=torch.from_numpy(ar[np.arange(m).clip(max=len(ar)-1)])
            return batch
        RoboTwinDataset.__getitem__=load
        import probe_b_steer_observe as observer
        observer.robot=lambda r,ids:alt(r)[list(ids)]
    replay(Exchange,opt.tag,opt.split,opt.ids)
