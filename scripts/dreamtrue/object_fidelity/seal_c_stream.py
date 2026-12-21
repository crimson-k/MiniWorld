"""Same fixed actor, commanded FK and predicted camera as in seal_forecast_photometry, for the C stream."""
import seal_forecast_photometry as p
from common import S
from rgb_io import sha,pred,key,length
import json,numpy as np,sys
def rawC(step,r):
    q=table[step,key(r)]
    native=S/('guideFinal'+step)/'raw'/(key(r)+'.npz')
    official=p.O/(step+'step')/'C/inference'
    assert q["binary_match"] and str(native)==q["raw"] and sha(native)==q["raw_sha256"]
    assert sha(pred(official,r))==q["reference_sha256"]
    with np.load(native) as z:
        assert str(z['task'])==r['task'] and int(z['episode'])==r['source_episode_index']
        check=str(z['step'])
        assert check.endswith('_step_'+step.zfill(8)+'.pt')
        x=z['bgr']
    assert x.shape==(length(r),240,320,3) and q["frames"]==len(x)
    return x,dict(raw=q['raw_sha256'],reference=q['reference_sha256'],checkpoint=check)
if __name__=="__main__":
    table={(v['step'],v['key']):v for v in json.loads((p.root/'C_prediction_provenance.json').read_text())}
    assert len(table)==240
    p.rawB=rawC
    p.seal=p.work/'command_forecast_C'
    idx=int(sys.argv[1])
    for step in ('3000','4000'):
        p.run(step,idx,5,'--probe'in sys.argv)
        if '--probe'in sys.argv:break

