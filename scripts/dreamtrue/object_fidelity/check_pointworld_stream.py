"""Run one full streaming sample with the B checkpoint and a null residual.
For interface verification only. Never write experimental results.
"""
import torch,os,json,tempfile,sys
from pathlib import Path
from miniworld import sample
from miniworld.pointworld_condition import MotionCondition,VERSION,DIGEST
from rgb_io import O,D,length,pred
def main():
    torch.set_num_threads(1)
    source=sample.read_checkpoint
    def test_weights(path):
        w,meta=source(path)
        u=torch.load(Path(os.environ['cause'])/'mediator12.pt',map_location='cpu',weights_only=True)['weights'][18,0][:,:32]
        with torch.random.fork_rng(devices=[]):extra=MotionCondition(1152,u).state_dict()
        w.update({'net.motion18.'+k:v for k,v in extra.items()})
        meta.update(pointworld_version=VERSION,pointworld_data=DIGEST)
        return w,meta
    sample.read_checkpoint=test_weights
    baseline=json.loads((O/'4000step/B/launch.json').read_text())
    args=baseline['args'].copy()+['--pointworld_forecast',str(Path(os.environ['pwdata'])/'trajectories')]
    r=max(map(json.loads,(D/'metadata_test.jsonl').read_text().splitlines()),key=length)
    with tempfile.TemporaryDirectory(dir=Path(os.environ['cause'])/'jobs')as t:
        temp=Path(t)
        (temp/'one.jsonl').write_text(json.dumps(r)+'\n')
        for k,v in [('dataset_metadata_path',temp/'one.jsonl'),('sample_num_videos',1),('sample_dir',temp/'sample')]:
            args[args.index('--'+k)+1]=str(v)
        sys.argv=['miniworld.sample',*args[3:],'--robotwin_work_queue']
        sample.main()
        p=pred(temp/'sample',r)
        from rgb_io import read_video
        assert len(read_video(p,[0,length(r)-1]))==2
        print('checked',length(r),p.stat().st_size)
if __name__=='__main__':main()
