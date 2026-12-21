"""Causal pathway check for the 18th-block signed intervention.
For a fixed latent, KV history, FK, step and noise, re-evaluate only the prefix
with no edit. At block 24 either cancel the transmitted change in a training-only
32-dimensional basis, subtract a same-norm shuffled correction, or cancel
everything for an exact negative test. No observed pose or future video.
"""
from probe_b_causal_xyedit import *
import probe_b_causal_xyedit as edit
class RefReached(Exception):pass
class PathDrop(Apply):
    def __init__(self,net):
        super().__init__(net)
        self.V=basis(24)
        self.virtual=False
        net.blocks[23].register_forward_hook(self.remove)
    def reset(self,n):
        r=sys._getframe(1).f_locals['r']
        assert r['episode_index'] in set(row['episode_index'] for row in sets[('dev'if opt.split=='train' else 'test')])
        super().reset(n)
        self.transmission=torch.zeros((n,24,2),device='cuda')
        self.begin=n*opt.start
    def inlet(self,x):
        self.intervene=any(k>=self.begin-1 for k in self.k)
        if not self.intervene:return
        caller=sys._getframe(1).f_locals
        self.virtual=True
        try:
            self.net._window_forward(x,caller['t'],*caller['args'],**caller['kwargs'])
            raise RuntimeError('No reference captured')
        except RefReached:pass
        finally:self.virtual=False
    def hook(self,m,inp,out):
        if self.virtual or not self.active or not self.intervene:return
        return super().hook(m,inp,out)
    def remove(self,m,inp,out):
        if not self.active or not self.intervene:return
        if self.virtual:
            self.immediate=out.detach().clone()
            raise RefReached()
        if opt.gate=='all':
            return self.immediate
        with torch.autocast('cuda',enabled=False):
            z=out.reshape(-1,300,1152).float()
            h=self.immediate.reshape_as(z).float()
            d=z-h
            correction=(d@self.V)@self.V.T
            self.transmission[self.k,self.step]=torch.stack([u[self.ix].square().sum((1,2)) for u in (d,correction)],-1)
            if opt.gate=='permuted':correction=correction[...,self.perm]
            if opt.gate=='skip':return
            return (z-correction).to(out.dtype).reshape_as(out)
    def seal(self,r,y,rgb):
        code=sha(y.half().contiguous().cpu().numpy().tobytes())
        if opt.gate in ('all','skip'):
            ref='base' if opt.gate=='all'else'xh18'+('p' if opt.sign==1 else 'n')
            with np.load(OUT/ref/(key(r)+'.npz'))as v:assert str(v['code'])==code,(code,str(v['code']))
            print('EXACT_CONTROL',ref,code[:16])
        assert set(self.calls[1:])=={24}
        save(r,opt.tag,y,rgb,track=self.track[1:].cpu().numpy(),transmission=self.transmission[1:].cpu().numpy(),settings=json.dumps(vars(opt),sort_keys=True))
        print('MEDIATION',key(r),round(time.monotonic()-self.start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('gate',choices=['projected','permuted','skip','all'])
    p.add_argument('sign',type=int,choices=[1,-1]);p.add_argument('ids',type=int,nargs='+')
    p.add_argument('--held',action='store_true')
    opt=p.parse_args()
    if opt.held:assert set(opt.ids)<=set(map(int,'920192 920242 920041 920143 920090 920294 920096 920190 920196'.split()))
    opt.layer=18;opt.lo=1;opt.hi=24;opt.gain=1.;opt.start=.4;opt.stop=1.
    opt.predicted_support='xyloc18';opt.regressor='xyreg18';opt.split='test'if opt.held else 'train'
    opt.odd=True;opt.symmetric=True;opt.anchor=False
    opt.axis=2;opt.turn=opt.opposite_half=opt.random=False
    edit.opt=opt
    replay(PathDrop,opt.tag,opt.split,opt.ids)
