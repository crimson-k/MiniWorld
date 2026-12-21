"""Second and third noise realizations for the frozen single-pass edit.
The seed substitution is applied before sampling. All variants skip the
identical per-row CUDA random tensors from the unchanged metadata sequence.
"""
from probe_b_causal_ref import *
import probe_b_causal_apply24 as live
import argparse
class Alt:
    def __init__(self,net):pass
    def reset(self,n):pass
    def seal(self,r,y,rgb):
        save(r,opt.tag,y,rgb,seed=int(opt.seed))
        print("SEED",key(r),int(opt.seed),time.monotonic()-self.start)
def main():
    global opt
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=[43,44]);p.add_argument('tag')
    p.add_argument('ids',nargs='+',type=int)
    p.add_argument('--sign',type=int,default=0,choices=[0,1,-1])
    p.add_argument('--random',action='store_true')
    p.add_argument('--score',action='store_true')
    opt=p.parse_args()
    base='base'+str(opt.seed)
    if opt.score:
        from probe_b_causal_reliability import main as calc
        import probe_b_causal_score as score
        import probe_b_causal_reliability as reliability
        pack=score.pack
        def source(row,name):
            if name=='base':name=base
            return pack(row,name)
        score.pack=reliability.pack=source
        for tag in opt.tag.split(','):calc(tag,set(opt.ids))
        return
    assert opt.tag==(base if opt.sign==0 else 'se'+str(opt.seed)+('r'if opt.random else '')+('p' if opt.sign==1 else 'n'))
    orig=b.sample.main
    def paired():
        k=sys.argv.index('--seed')+1
        assert sys.argv[k]=='42'
        sys.argv[k]=str(opt.seed)
        orig()
    b.sample.main=paired
    opt.lo=1;opt.hi=24;opt.gain=1.;opt.start=.4;opt.stop=1.
    opt.predicted_support='sr24';opt.regressor='r24state';opt.split='test'
    opt.odd=True;opt.symmetric=True;opt.anchor=False
    live.opt=opt
    replay(Alt if opt.sign==0 else live.Apply,opt.tag,'test',opt.ids)
    if opt.sign==0:
        names=[r for r in rows('test')if r['episode_index']in opt.ids]
        for r in names:
            with np.load(OUT/'base'/(key(r)+'.npz'))as z,np.load(OUT/base/(key(r)+'.npz'))as u:
                assert str(z['code'])!=str(u['code'])
                assert str(z['first'])==str(u['first'])
if __name__=='__main__':main()

