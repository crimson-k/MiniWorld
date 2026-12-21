"""Inference-only test of layer-18 controls transferred from B4000 to B3000.
The controller was trained on frozen 4000-step model activations. We never update
the generator, the read head or the spatial selector. Always score vs B3000.
"""
from probe_b_causal_ref import *
import probe_b_causal_xyedit as edit
from probe_b_split import sets
import argparse
class NoEdit:
    def __init__(self,net):pass
    def reset(self,n):pass
    def seal(self,r,y,rgb):
        save(r,'native3',y,rgb,checkpoint=3000)
        print("BASE3000",key(r),time.monotonic()-self.start)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('ids',nargs='+',type=int)
    p.add_argument('--score',action='store_true')
    opt=p.parse_args()
    assert set(opt.ids)<=set(a['episode_index']for a in sets['dev'])
    if opt.score:
        from probe_b_causal_reliability import main as calc
        import probe_b_causal_score as score
        import probe_b_causal_reliability as reliability
        pack=score.pack
        def source(row,name):return pack(row,'native3' if name=='base' else name)
        score.pack=reliability.pack=source
        for tag in opt.tag.split(','):calc(tag,set(opt.ids))
        return
    assert opt.tag in {'native3','xt3p','xt3n','xt3rp','xt3rn'}
    launch=[json.loads((Path(os.environ['out'])/(str(k)+'step')/'B'/'launch.json').read_text()) for k in (3000,4000)]
    best,base=launch
    assert all(best[c]==base[c] for c in ('dataset','metadata_sha256','action_stat_sha256','heldout'))
    assert [i for i,(x,y) in enumerate(zip(best['args'],base['args'])) if x!=y]==[14,16]
    assert best['args'][14]==best['checkpoint'] and best['step']==3000
    original=b.sample.main
    def inference():
        assert sys.argv.count(base['checkpoint'])==1
        sys.argv[sys.argv.index(base['checkpoint'])]=best['checkpoint']
        assert sys.argv[sys.argv.index('--seed')+1]=='42'
        print('FROZEN TRANSFER',best['checkpoint'],opt.tag,flush=True)
        original()
    b.sample.main=inference
    opt.layer=18;opt.lo=1;opt.hi=24;opt.gain=1.;opt.start=.4;opt.stop=1.
    opt.predicted_support='xyloc18';opt.regressor='xyreg18';opt.split='train'
    opt.odd=True;opt.symmetric=True;opt.anchor=False
    opt.axis=2;opt.turn=opt.opposite_half=False
    opt.random=opt.tag.startswith('xt3r');opt.sign=1 if opt.tag.endswith('p')else -1
    opt.checkpoint=3000;opt.controller=4000
    edit.opt=opt
    replay(NoEdit if opt.tag=='native3' else edit.Apply,opt.tag,'train',opt.ids)
if __name__=='__main__':main()
