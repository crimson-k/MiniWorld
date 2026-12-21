"""Lock and score the MiniWorld renders. Pass frame outputs unchanged to the existing scorer."""
from score_closed_dev import run,root,area
from rgb_io import rows,key,pred,length
import sys,json
def score(kind,probe):
    source=root/('train_armcmd_'+kind+'4000')
    tag=kind+'_actual_arm_same_command'+('_trial'if probe else '')
    dest=root/tag
    dest.mkdir(exist_ok=False)
    group={(r['task'],r['episode'])for r in json.loads((area/'development_inputs.json').read_text())}
    work=sorted([r for r in rows('dev')if(r['task'],r['source_episode_index'])in group],key=length,reverse=True)
    assert len(work)==8
    for r in work[:1 if probe else 8]:
        actual=pred(source,r)
        assert actual.is_file() and (source/'raw'/(key(r)+'.npz')).is_file(),actual
        (dest/(key(r)+'.mp4')).symlink_to(actual)
    run(tag,probe)
if __name__=='__main__':score(sys.argv[1],'--probe'in sys.argv)

