"""Exercise the longest heldout clip using B plus test adapters.
All material goes in a temporary directory. No D metric is published."""
import os,sys,tempfile,subprocess as sp,runpy,json
from pathlib import Path

def sample_probe():
    import torch
    from miniworld import sample
    from miniworld.physics_condition import Physics,ObjectTrajectory
    torch.set_num_threads(1)
    source=sample.read_checkpoint
    def test_weights(path):
        w,meta=source(path)
        p=Physics.__new__(Physics)
        p.variant=os.environ['dvariant']
        with torch.random.fork_rng(devices=[]):
            if p.variant=='d4':
                from miniworld.d4 import D4Data,ReadWrite
                assert 'D4_LABELS' not in os.environ
                p=D4Data.__new__(D4Data)
                branch=ReadWrite(1152)
                w.update({'net.d4.'+k:v for k,v in branch.state_dict().items()})
            elif p.variant=='dual_physics':
                from miniworld.d15_data import D15Data
                from miniworld.dual_physics import DualPhysics
                p=D15Data.__new__(D15Data)
                p.bias=float(os.environ['D15_BIAS'])
                p.weight=float(os.environ['D15_LOSS'])
                p.negative_bias=float(os.environ.get("D15_NEGATIVE",0.))
                torch.random.default_generator.manual_seed(42)
                branch=DualPhysics(1152,p.bias)
                torch.nn.init.normal_(branch.write.weight,std=.001)
                w.update({'net.dual.'+k:v for k,v in branch.state_dict().items()})
            elif p.variant=='physx_firstview':
                from miniworld.physx_firstview import FirstViewData,FirstViewAppearance
                p=FirstViewData.__new__(FirstViewData)
                # Activate the input path during the smoke test. Formal evaluation
                # loads all tensors strictly from the actual D3 checkpoint instead.
                torch.random.default_generator.manual_seed(42)
                branch=FirstViewAppearance(1152)
                torch.nn.init.normal_(branch.temporal.weight,std=0.0005)
                weights=branch.state_dict()
                w.update({'net.firstview.'+k:v for k,v in weights.items()})
            elif p.variant=='physx_transport':
                from miniworld.physx_transport import SurfaceData, RigidBranch
                from types import SimpleNamespace
                p=SurfaceData.__new__(SurfaceData)
                p.variant='physx_transport'
                p.split_head=bool(int(os.environ['MW_SURFACE_HEAD']))
                fake=SimpleNamespace(vace=SimpleNamespace(patch=SimpleNamespace(out_features=1152)),final_layer=None)
                weights=RigidBranch(fake,False).state_dict()
                w.update({'net.rigid.'+k:v for k,v in weights.items()})
                if p.split_head:
                    w.update({'net.rigid.foreground.'+k[len('net.final_layer.'):]:v for k,v in w.items() if k.startswith('net.final_layer.')})
            elif p.variant=='physx18':
                weights=ObjectTrajectory(1152).state_dict()
                w.update({'net.motion18.'+k:v for k,v in weights.items()})
            else:
                assert p.variant=='physx_mask'
                w['net.vace.object_mask.weight']=torch.zeros(64,1,4,8,8)
        meta.update(p.signature())
        return w,meta
    sample.read_checkpoint=test_weights
    sys.argv=['eval_physx.py','4000','sample','probe']
    runpy.run_path('eval_physx.py',run_name='__main__')

def main():
    with tempfile.TemporaryDirectory(dir=os.environ['dwork'])as t:
        trial=Path(t)
        os.environ['MW_PILOT_DIR']=t
        os.environ['dwork']=t
        base,=Path(os.environ['bref']).glob('epoch_*_step_00004000.pt')
        (trial/base.name).symlink_to(base)
        sp.run([sys.executable,__file__,'sample_probe'],check=True)
        for action in ('restore','score','score_c'):
            sp.run([sys.executable,'eval_physx.py','4000',action,'probe'],check=True)
        for p in [trial,trial/'C_restored']:
            assert json.loads((p/'summary.json').read_text())['complete_episodes']==1
        print('PASS: native + restored + two scores, transient interface test only')
if __name__=='__main__':
    if sys.argv[1:]==['sample_probe']:sample_probe()
    else:main()
